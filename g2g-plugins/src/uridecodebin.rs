// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! URI-scheme handlers for [`Registry::build_uridecodebin`], the `uridecodebin`
//! front door. Each maps a URI scheme to one of the concrete g2g sources
//! and is gated to that source's feature, so an app registers only the schemes
//! its build supports:
//!
//! ```ignore
//! use g2g_core::runtime::{is_raw_video, Registry, ElementFactory};
//! use g2g_plugins::uridecodebin;
//!
//! let mut reg = Registry::new();
//! reg.register_uri(uridecodebin::udp_handler())          // udp://host:port
//!    .register_uri(uridecodebin::file_handler())         // file:///clip.mp4
//!    .register(ElementFactory::of::<FfmpegH264Dec>("h264dec", |_| Box::new(FfmpegH264Dec::new())));
//! let graph = reg.build_uridecodebin("udp://0.0.0.0:5004", sink, &is_raw_video, 4)?;
//! ```
//!
//! The handler builds the source *from the URI* (parsing host:port / path),
//! reports the media type it produces, and the registry auto-plugs the decode
//! chain down to the target. Geometry is resolved at runtime negotiation, so a
//! handler's declared caps only name the media type the decoder is plugged for.

use alloc::boxed::Box;

#[cfg(feature = "std")]
use g2g_core::log::short_type_name;
use g2g_core::runtime::{DynMultiOutputElement, PadKind, PadRequest};
use g2g_core::runtime::{DynSourceLoop, Uri, UriError, UriSource, UriSourceFactory};
use g2g_core::Caps;

#[cfg(feature = "dash")]
use crate::dashsrc::{DashSrc, FirstMedia, DASHSRC};
#[cfg(feature = "dash")]
use g2g_core::runtime::apply_props;

#[cfg(feature = "std")]
#[path = "playbin_tracks.rs"]
mod tracks;
#[cfg(feature = "std")]
pub use tracks::{
    file_track_playbin, FileTrackPlaybin, PlaybinTrack, PlaybinTrackChoice, PlaybinTrackSelection,
};

/// H.264 at any geometry: the media type the H.264 sources declare. Real
/// dimensions ride in-band in the SPS and are resolved at negotiation.
#[cfg(any(feature = "udp-ingress", feature = "rtsp"))]
fn h264_any() -> Caps {
    Caps::CompressedVideo {
        codec: g2g_core::VideoCodec::H264,
        width: g2g_core::Dim::Any,
        height: g2g_core::Dim::Any,
        framerate: g2g_core::Rate::Any,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
        alignment: g2g_core::BitstreamAlignment::Unspecified,
    }
}

/// `udp://host:port` -> [`UdpSrc`](crate::udpsrc::UdpSrc): raw RTP H.264 ingest.
#[cfg(feature = "udp-ingress")]
pub fn udp_handler() -> UriSourceFactory {
    UriSourceFactory::new("udp", |uri: &Uri| {
        // `rest` is the bare authority `host:port` for udp://.
        let addr = uri.rest.parse().map_err(|_| UriError::Malformed)?;
        Ok(UriSource {
            source: Box::new(crate::udpsrc::UdpSrc::new(addr)),
            caps: h264_any(),
            has_clean_aperture: false,
        })
    })
}

/// `rtsp://...` -> [`RtspSrc`](crate::rtspsrc::RtspSrc): the full URI is handed
/// to retina, which parses it.
#[cfg(feature = "rtsp")]
pub fn rtsp_handler() -> UriSourceFactory {
    UriSourceFactory::new("rtsp", |uri: &Uri| {
        Ok(UriSource {
            source: Box::new(crate::rtspsrc::RtspSrc::new(uri.raw)),
            caps: h264_any(),
            has_clean_aperture: false,
        })
    })
}

/// Assemble the A/V fan-out for an RTSP stream that carries both tracks:
/// one [`RtspSrcN`](crate::rtspsrcn::RtspSrcN) session with a video pad and an
/// audio pad, each decoding to its own auto sink. `Ok(None)` (decline, so the
/// single-stream [`rtsp_handler`] takes over) when the SDP offered no audio.
/// Network-free assembly: `tracks` comes from a DESCRIBE the caller already did.
#[cfg(all(feature = "rtsp", feature = "std"))]
pub fn build_rtsp_av_fanout(
    reg: &Registry,
    sinks: &PlaybinSinks<'_>,
    url: &str,
    tracks: &crate::rtspsrcn::RtspTracks,
) -> Result<Option<Graph<GraphNode>>, ParseError> {
    use crate::rtspsrcn::{negotiation_audio_caps, RtspSrcN, AUDIO_PORT, VIDEO_PORT};

    let Some(audio) = tracks.audio.as_ref().map(negotiation_audio_caps) else {
        return Ok(None);
    };
    let mut graph: Graph<GraphNode> = Graph::new();
    let src = graph.add_fanout_src(
        GraphNodeRef::fanout_source(RtspSrcN::new(url).with_tracks(tracks)),
        2,
    );
    let ports = [src.output(VIDEO_PORT as u8), src.output(AUDIO_PORT as u8)];
    let av = [
        uncropped_port(tracks.video.clone(), true),
        uncropped_port(audio, false),
    ];
    wire_av_ports(reg, sinks, &mut graph, &ports, &av)?;
    Ok(Some(graph))
}

/// The `playbin uri=rtsp://...` fan-out hook: DESCRIBE the stream and,
/// when it carries audio as well as video, build the two-pad graph over one
/// session. Declines (`Ok(None)`) for a non-`rtsp` URI, an unreachable server,
/// or a video-only stream, leaving the single-stream [`rtsp_handler`] to plug
/// the plain video chain. Network-coupled: validated against a live server, not
/// in CI.
#[cfg(all(feature = "rtsp", feature = "std"))]
pub fn rtsp_playbin(
    reg: &Registry,
    sinks: &PlaybinSinks<'_>,
    uri: &str,
) -> Result<Option<Graph<GraphNode>>, ParseError> {
    let Some(parsed) = Uri::parse(uri) else {
        return Ok(None);
    };
    if parsed.scheme != "rtsp" || parsed.rest.is_empty() {
        return Ok(None);
    }
    let Some(tracks) =
        crate::rtspsrcn::blocking_probe_tracks(parsed.raw, crate::rtspsrcn::DEFAULT_USER_AGENT)
    else {
        return Ok(None);
    };
    build_rtsp_av_fanout(reg, sinks, parsed.raw, &tracks)
}

/// The lone-`fallbacksrc` URI fan-out hook for RTSP, the open-ported
/// sibling of [`rtsp_playbin`]: `DESCRIBE` the stream and, when it carries audio
/// as well as video, carry both tracks off one session as fan-out ports, so each
/// gets its own `fallbackswitch` and sink.
///
/// The head is the session itself, with no demuxer after it: `RtspSrcN` produces
/// both tracks, so a restart rebuilds the whole session rather than a byte source
/// under a demuxer. Declines (`Ok(None)`) a non-`rtsp` URI, an unreachable
/// server, and a video-only stream (one kind does not fan out), leaving the
/// single-stream expansion to build the line. Network-coupled: validated against
/// a live server, not in CI.
#[cfg(all(feature = "rtsp", feature = "std"))]
pub fn rtsp_uri_fanout(_reg: &Registry, uri: &str) -> Result<Option<UriFanout>, ParseError> {
    let Some(parsed) = Uri::parse(uri) else {
        return Ok(None);
    };
    if parsed.scheme != "rtsp" || parsed.rest.is_empty() {
        return Ok(None);
    }
    let Some(tracks) =
        crate::rtspsrcn::blocking_probe_tracks(parsed.raw, crate::rtspsrcn::DEFAULT_USER_AGENT)
    else {
        return Ok(None);
    };
    Ok(rtsp_track_fanout(parsed.raw, &tracks))
}

/// The fan-out of an RTSP stream that carries both tracks, the
/// network-free half of [`rtsp_uri_fanout`]: `tracks` comes from a `DESCRIBE`
/// the caller already did. `None` when the SDP offered no audio, so the port
/// order matches [`VIDEO_PORT`](crate::rtspsrcn::VIDEO_PORT) /
/// [`AUDIO_PORT`](crate::rtspsrcn::AUDIO_PORT).
#[cfg(all(feature = "rtsp", feature = "std"))]
pub fn rtsp_track_fanout(url: &str, tracks: &crate::rtspsrcn::RtspTracks) -> Option<UriFanout> {
    use crate::rtspsrcn::{negotiation_audio_caps, RtspSrcN};
    use g2g_core::fanout::DynMultiOutputSource;

    let audio = tracks.audio.as_ref().map(negotiation_audio_caps)?;
    let session = {
        let (url, tracks) = (url.to_string(), tracks.clone());
        move || Box::new(RtspSrcN::new(&url).with_tracks(&tracks)) as Box<dyn DynMultiOutputSource>
    };
    Some(UriFanout {
        head: UriFanoutHead::FanoutSource {
            source: session(),
            rebuild: Box::new(move || Ok(session())),
        },
        ports: Vec::from([
            uncropped_port(tracks.video.clone(), true),
            uncropped_port(audio, false),
        ]),
        other_sources: Vec::new(),
    })
}

/// `file:///path` -> the source matching what the file's header says it is: an
/// ISO-BMFF file gets [`Mp4Src`](crate::mp4src::Mp4Src) (which demuxes its first
/// video track and declares that track's codec), anything else a [`FileSrc`](crate::filesrc::FileSrc) declaring the
/// sniffed caps, so `decodebin` plugs the demux / parse chain that type needs.
/// Content, not extension: a `.h264` elementary stream or an `.mkv` is not an
/// MP4 and used to reach `Mp4Src` anyway. `rest` is the absolute path (the
/// `file://` authority is empty, so `file:///a/b` leaves `/a/b`).
#[cfg(feature = "std")]
pub fn file_handler() -> UriSourceFactory {
    UriSourceFactory::new("file", |uri: &Uri| {
        if uri.rest.is_empty() {
            return Err(UriError::Malformed);
        }
        #[cfg(feature = "hls")]
        if hls_url(uri.scheme, uri.rest).is_some() {
            return hls_source(uri);
        }
        #[cfg(feature = "dash")]
        if names_mpd(uri) {
            return Ok(dash_source(uri));
        }
        let path = file_uri_rest_to_path(uri.rest).ok_or(UriError::Malformed)?;
        let path = path.as_str();
        let prefix = read_sniff_window(path).ok_or(UriError::Unreadable)?;
        match crate::typefind::sniff_caps(&prefix).ok_or(UriError::UnknownContent)? {
            Caps::ByteStream {
                encoding: ByteStreamEncoding::IsoBmff,
            } => {
                let mut source = crate::mp4src::Mp4Src::new(path);
                // Mp4Src parses only avc1, hvc1, hev1, mp4v, av01 and encv sample entries
                let Ok((caps, has_clean_aperture)) = source.probe_stream() else {
                    let caps = Caps::ByteStream {
                        encoding: ByteStreamEncoding::Mp4,
                    };
                    return Ok(UriSource {
                        source: Box::new(crate::filesrc::FileSrc::new(path, caps.clone())),
                        caps,
                        has_clean_aperture: false,
                    });
                };
                Ok(UriSource {
                    source: Box::new(source),
                    caps,
                    has_clean_aperture: crops_clean_aperture(path, has_clean_aperture),
                })
            }
            caps => Ok(UriSource {
                source: Box::new(crate::filesrc::FileSrc::new(path, caps.clone())),
                caps,
                has_clean_aperture: false,
            }),
        }
    })
}

/// `hls://host/path.m3u8` -> [`HlsSrc`](crate::hlssrc::HlsSrc): single-stream
/// HLS playback. The `hls` scheme maps to an `https` origin for fetching; the
/// declared media type is `ByteStream{MpegTs}` (the dominant HLS packaging), so
/// the registry auto-plugs `tsdemux -> decode`. This is the fallback the
/// [`hls_playbin`] fan-out hook defers to (a media-only playlist, a single-stream
/// variant, or a network failure during the master probe).
#[cfg(feature = "hls")]
pub fn hls_handler() -> UriSourceFactory {
    UriSourceFactory::new("hls", hls_source)
}

// gst's `uridecodebin` plays an http playlist or MPD URL, any other http URL is refused
#[cfg(any(feature = "hls", feature = "dash"))]
pub fn adaptive_http_handlers() -> [UriSourceFactory; 2] {
    [
        UriSourceFactory::new("http", adaptive_source),
        UriSourceFactory::new("https", adaptive_source),
    ]
}

#[cfg(any(feature = "hls", feature = "dash"))]
fn adaptive_source(uri: &Uri) -> Result<UriSource, UriError> {
    #[cfg(feature = "dash")]
    if names_mpd(uri) {
        return Ok(dash_source(uri));
    }
    #[cfg(feature = "hls")]
    return hls_source(uri);
    #[cfg(not(feature = "hls"))]
    Err(UriError::UnknownContent)
}

#[cfg(any(feature = "hls", feature = "dash"))]
fn names_file_type(path_and_query: &str, extension: &str) -> bool {
    let path = path_and_query
        .split(['?', '#'])
        .next()
        .unwrap_or(path_and_query);
    path.to_ascii_lowercase().ends_with(extension)
}

#[cfg(feature = "dash")]
fn names_mpd(uri: &Uri) -> bool {
    matches!(uri.scheme, "http" | "https" | "file") && names_file_type(uri.rest, ".mpd")
}

#[cfg(feature = "dash")]
fn dash_source(uri: &Uri) -> UriSource {
    UriSource {
        source: Box::new(DashSrc::new(uri.raw)),
        caps: Caps::ByteStream {
            encoding: ByteStreamEncoding::IsoBmff,
        },
        has_clean_aperture: false,
    }
}

#[cfg(feature = "hls")]
fn hls_source(uri: &Uri) -> Result<UriSource, UriError> {
    if uri.rest.is_empty() {
        return Err(UriError::Malformed);
    }
    let url = hls_url(uri.scheme, uri.rest).ok_or(UriError::UnknownContent)?;
    Ok(UriSource {
        source: Box::new(crate::hlssrc::HlsSrc::new(url)),
        caps: Caps::ByteStream {
            encoding: g2g_core::ByteStreamEncoding::MpegTs,
        },
        has_clean_aperture: false,
    })
}

#[cfg(feature = "hls")]
const HLS_PLAYLIST_EXTENSION: &str = ".m3u8";

// `hls://` fetches over https, an http(s) or file URL plays only when its path names a playlist
#[cfg(feature = "hls")]
fn hls_url(scheme: &str, rest: &str) -> Option<String> {
    let names_playlist = names_file_type(rest, HLS_PLAYLIST_EXTENSION);
    match scheme {
        "hls" => Some(alloc::format!("https://{rest}")),
        "http" | "https" | "file" if names_playlist => Some(alloc::format!("{scheme}://{rest}")),
        _ => None,
    }
}

/// `v4l2:///dev/videoN` -> [`V4l2Src`](crate::v4l2src::V4l2Src): YUYV capture.
/// `rest` is the device path.
#[cfg(all(target_os = "linux", feature = "v4l2"))]
pub fn v4l2_handler() -> UriSourceFactory {
    UriSourceFactory::new("v4l2", |uri: &Uri| {
        if uri.rest.is_empty() {
            return Err(UriError::Malformed);
        }
        Ok(UriSource {
            source: Box::new(crate::v4l2src::V4l2Src::new(uri.rest)),
            caps: Caps::RawVideo {
                format: g2g_core::RawVideoFormat::Yuyv,
                width: g2g_core::Dim::Any,
                height: g2g_core::Dim::Any,
                framerate: g2g_core::Rate::Any,
                interlace: g2g_core::Interlace::Any,
                colorimetry: g2g_core::Colorimetry::UNKNOWN,
                pixel_aspect: g2g_core::PixelAspect::Any,
            },
            has_clean_aperture: false,
        })
    })
}

/// Bytes read to probe the container's `Tracks` for the `playbin` auto-fan-out.
/// `Tracks` sits near the front of a Matroska Segment, so a few MiB is ample.
#[cfg(feature = "std")]
const PLAYBIN_PROBE_BYTES: u64 = 4 * 1024 * 1024;

/// Per-port decode-chain search depth, matching the `decodebin` / `playbin` macro.
#[cfg(feature = "std")]
pub const PLAYBIN_MAX_DEPTH: usize = 6;

#[cfg(feature = "std")]
use alloc::string::{String, ToString};
#[cfg(feature = "std")]
use alloc::vec::Vec;
#[cfg(feature = "std")]
use g2g_core::runtime::{
    is_raw_audio, is_raw_video, ContainerStreams, DecodebinError, GraphNode, GraphNodeRef,
    ParseError, PlaybinSinks, PrimaryStream, Registry, UriFanout, UriFanoutHead, UriFanoutPort,
};
#[cfg(feature = "std")]
use g2g_core::stream::StreamType;
#[cfg(feature = "hls")]
use g2g_core::AudioFormat;
#[cfg(feature = "std")]
use g2g_core::{ByteStreamEncoding, Graph};

/// file:// probe: read a bounded prefix of the URI's file for container sniffing.
/// `None` for a non-`file://` URI or an unreadable file (the hook then declines),
/// else the absolute path (for the byte source) plus the prefix bytes.
///
/// An unreadable file is reported before declining: the decline falls back to
/// extension-guessed caps, whose downstream error would never mention the file.
#[cfg(feature = "std")]
fn open_file_prefix(uri: &str) -> Option<(alloc::string::String, Vec<u8>)> {
    let path = file_uri_path(uri)?;
    let prefix = read_file_prefix(&path, PLAYBIN_PROBE_BYTES)?;
    Some((path, prefix))
}

#[cfg(feature = "std")]
fn file_uri_path(uri: &str) -> Option<String> {
    let parsed = Uri::parse(uri)?;
    if parsed.scheme != "file" || parsed.rest.is_empty() {
        return None;
    }
    file_uri_rest_to_path(parsed.rest)
}

#[cfg(feature = "std")]
pub(crate) fn file_uri_rest_to_path(rest: &str) -> Option<String> {
    // windows rejects `/C:/clip.mp4` with os error 123
    let path = match rest.strip_prefix('/') {
        Some(path)
            if cfg!(windows)
                && matches!(path.as_bytes(), [drive, b':', ..] if drive.is_ascii_alphabetic()) =>
        {
            path
        }
        _ => rest,
    };
    String::from_utf8(crate::dataurisrc::percent_decode(path)?).ok()
}

/// The first `bytes` of `path`, or `None` if it cannot be opened or read. An
/// unreadable file is reported here (as `FileSrc`, since every caller that
/// probes goes on to read it with one) because a caller that declines on `None`
/// would otherwise fail somewhere that never mentions the file.
#[cfg(feature = "std")]
fn read_file_prefix(path: &str, bytes: u64) -> Option<Vec<u8>> {
    use std::io::Read;
    let mut prefix = Vec::new();
    open_for_probe(path)?
        .take(bytes)
        .read_to_end(&mut prefix)
        .ok()?;
    Some(prefix)
}

#[cfg(feature = "std")]
fn read_sniff_window(path: &str) -> Option<Vec<u8>> {
    crate::typefind::read_sniff_window(&mut open_for_probe(path)?).ok()
}

#[cfg(feature = "std")]
fn open_for_probe(path: &str) -> Option<std::fs::File> {
    std::fs::File::open(path)
        .map_err(|e| {
            crate::filesink::path_io_err(
                short_type_name::<crate::filesrc::FileSrc>(),
                "open",
                path,
                e,
            )
        })
        .ok()
}

/// Parse a closed-caption request from a `playbin` URI fragment, returning the URI
/// with the fragment stripped (so the file path opens) plus the selected caption
/// service. Closed captions are not discoverable up front (they ride in the video
/// SEI, not a container track), so an explicit `#closed-captions=` (alias `#cc=`)
/// fragment opts them in, the file-container analog of the HLS `#subtitle-lang=`
/// hint. Accepts `cc1`..`cc4` (CEA-608 channels), `service-N` / `708-N` (CEA-708
/// services), or a bare `on` / `1` (= CC1); an unrecognised value yields `None`.
#[cfg(feature = "std")]
fn cc_request(uri: &str) -> (alloc::string::String, Option<crate::ccextract::CcSource>) {
    let (base, frag) = uri.split_once('#').unwrap_or((uri, ""));
    let mut cc = None;
    for kv in frag.split('&').filter(|s| !s.is_empty()) {
        if let Some((k, v)) = kv.split_once('=') {
            if k == "closed-captions" || k == "cc" {
                cc = parse_cc_source(v);
            }
        }
    }
    (base.to_string(), cc)
}

/// Map a `#closed-captions=` value to a [`CcSource`](crate::ccextract::CcSource).
#[cfg(feature = "std")]
fn parse_cc_source(v: &str) -> Option<crate::ccextract::CcSource> {
    crate::ccextract::CcSource::parse(v)
}

/// The byte source a probed container's multi-output demuxer reads. Built from
/// the path and the container, not from the `file://` URI handler (which
/// self-demuxes MP4 and would emit elementary video, not bytes).
#[cfg(feature = "std")]
fn byte_source(path: &str, encoding: ByteStreamEncoding) -> Box<dyn DynSourceLoop> {
    Box::new(crate::filesrc::FileSrc::new(
        path,
        Caps::ByteStream { encoding },
    ))
}

/// The open-ported fan-out of a probed container: a source of its bytes,
/// a rebuild of that source (what `RestartSrc` calls when it dies), the demuxer,
/// and one port entry per forwardable stream in port order. `make` is called once
/// for the running source and again for every rebuild, so it carries its own URI.
#[cfg(feature = "std")]
fn byte_fanout(
    make: impl Fn() -> Box<dyn DynSourceLoop> + Send + 'static,
    encoding: ByteStreamEncoding,
    demux: Box<dyn DynMultiOutputElement>,
    av: &[UriFanoutPort],
) -> UriFanout {
    UriFanout {
        head: UriFanoutHead::Demux {
            source: make(),
            rebuild: Box::new(move || Ok((make(), Caps::ByteStream { encoding }))),
            demux,
        },
        ports: av.to_vec(),
        other_sources: Vec::new(),
    }
}

#[cfg(feature = "std")]
fn uncropped_port(caps: Caps, video: bool) -> UriFanoutPort {
    UriFanoutPort {
        caps,
        stream_type: match video {
            true => StreamType::Video,
            false => StreamType::Audio,
        },
        has_clean_aperture: false,
    }
}

// a container's probe can match bytes of another container, so each fan-out hook takes only its own
#[cfg(feature = "std")]
fn is_container(caps: &Caps, encodings: &[ByteStreamEncoding]) -> bool {
    matches!(caps, Caps::ByteStream { encoding } if encodings.contains(encoding))
}

// each port typed by its caps, as the decodebin fan-out reads them
#[cfg(feature = "std")]
fn uncropped_ports(caps: Vec<Caps>) -> Vec<UriFanoutPort> {
    caps.into_iter()
        .map(|caps| UriFanoutPort {
            stream_type: StreamType::of(&caps),
            caps,
            has_clean_aperture: false,
        })
        .collect()
}

// `location` names the file in the warning a build without the metadata feature gives
#[cfg(feature = "std")]
fn mp4_ports(
    location: &str,
    moov: &[u8],
    tracks: &[crate::mp4demuxn::Mp4StreamInfo],
) -> Vec<UriFanoutPort> {
    let cropped = crate::mp4demuxn::clean_aperture_tracks(moov);
    tracks
        .iter()
        .map(|track| UriFanoutPort {
            stream_type: StreamType::of(&track.caps),
            caps: track.caps.clone(),
            has_clean_aperture: crops_clean_aperture(location, cropped.contains(&track.track_id)),
        })
        .collect()
}

#[cfg(all(feature = "std", feature = "metadata"))]
fn crops_clean_aperture(_location: &str, has_clean_aperture: bool) -> bool {
    has_clean_aperture
}

// without the metadata feature no crop rectangle reaches a videocrop
#[cfg(all(feature = "std", not(feature = "metadata")))]
fn crops_clean_aperture(location: &str, has_clean_aperture: bool) -> bool {
    if has_clean_aperture {
        g2g_core::g2g_warn!(
            g2g_core::log::Target::category("decodebin"),
            "{location}: shows the whole picture of a track with a clean aperture, cropping it needs the metadata feature"
        );
    }
    false
}

/// [`byte_fanout`] over a `file://` container: the path its byte source reads.
#[cfg(feature = "std")]
fn file_fanout(
    path: &str,
    encoding: ByteStreamEncoding,
    demux: Box<dyn DynMultiOutputElement>,
    av: &[UriFanoutPort],
) -> UriFanout {
    let owned = path.to_string();
    byte_fanout(move || byte_source(&owned, encoding), encoding, demux, av)
}

/// A `file://` Matroska container probed into what every consumer of it needs:
/// the path its byte source reads, the parsed header (which also holds the
/// subtitle tracks), and the forwardable streams in port order.
#[cfg(feature = "std")]
struct MkvProbe {
    path: alloc::string::String,
    header: crate::matroska::MatroskaDemuxer,
    infos: Vec<crate::mkvdemux::MkvStreamInfo>,
}

/// Probe a `file://` URI as Matroska. `None` for a non-`file://` URI, an
/// unreadable file, or a container with no forwardable Matroska track.
#[cfg(feature = "std")]
fn mkv_probe(uri: &str) -> Option<MkvProbe> {
    let (path, prefix) = open_file_prefix(uri)?;
    let mut header = crate::matroska::MatroskaDemuxer::new();
    header.push_data(&prefix);
    let infos = crate::mkvdemux::forwardable_streams(&header);
    if infos.is_empty() {
        return None;
    }
    Some(MkvProbe {
        path,
        header,
        infos,
    })
}

#[cfg(feature = "std")]
impl MkvProbe {
    const ENCODING: ByteStreamEncoding = ByteStreamEncoding::Matroska;

    fn av(&self) -> Vec<UriFanoutPort> {
        self.infos
            .iter()
            .map(|i| uncropped_port(i.caps.clone(), i.video))
            .collect()
    }

    fn demux(&self) -> Box<dyn DynMultiOutputElement> {
        Box::new(crate::mkvdemux::MkvDemuxN::from_stream_infos(&self.infos))
    }

    fn fanout(&self) -> UriFanout {
        file_fanout(&self.path, Self::ENCODING, self.demux(), &self.av())
    }
}

/// The `playbin uri=X` auto-fan-out hook for Matroska / WebM: probe a
/// `file://` MKV container, then assemble `FileSrc -> MkvDemuxN -> {decode -> auto
/// sink}` with one branch per forwardable stream, the multi-stream form of
/// `playbin`. Register it with [`Registry::register_playbin`] (done by
/// [`default_registry`]).
///
/// Declines (`Ok(None)`, so the parser tries the next hook / falls back to
/// single-stream `playbin`) for a non-`file://` URI, an unreadable file, or a
/// non-Matroska container. A probed MKV whose per-port decode chain cannot be
/// plugged (no decoder feature compiled in) is an error, not a decline.
///
/// [`default_registry`]: crate::registry::default_registry
#[cfg(feature = "std")]
pub fn mkv_playbin(
    reg: &Registry,
    sinks: &PlaybinSinks<'_>,
    uri: &str,
) -> Result<Option<Graph<GraphNode>>, ParseError> {
    mkv_playbin_tracks(reg, sinks, uri, None)
}

#[cfg(feature = "std")]
fn mkv_playbin_tracks(
    reg: &Registry,
    sinks: &PlaybinSinks<'_>,
    uri: &str,
    picker: Option<&mut tracks::TrackPicker>,
) -> Result<Option<Graph<GraphNode>>, ParseError> {
    let (uri, cc) = cc_request(uri);
    let Some(mut probe) = mkv_probe(&uri) else {
        return Ok(None);
    };
    let mut subtitles = crate::mkvdemux::subtitle_streams(&probe.header);
    let mut cc = cc;
    if let Some(picker) = picker {
        cc = cc.filter(|_| picker.uses_uri_captions());
        let select =
            |info: &crate::mkvdemux::MkvStreamInfo, picker: &mut tracks::TrackPicker, eligible| {
                let track = probe
                    .header
                    .tracks()
                    .iter()
                    .find(|track| track.number == info.track_number);
                let stream = track.and_then(crate::mkvdemux::MkvDemux::track_to_stream);
                let caps = stream.as_ref().map_or(&info.caps, |stream| &stream.caps);
                let tags = tracks::matroska_tags(&probe.header, info.track_number);
                picker.push(caps, tags, eligible)
            };
        probe.infos.retain(|info| select(info, picker, true));
        subtitles.retain(|info| select(info, picker, cc.is_none()));
        picker.validate(&uri)?;
    }
    let av = probe.av();
    if let Some(video_idx) = probe.infos.iter().position(|i| i.video) {
        // An explicit `#closed-captions=` request overlays the in-SEI captions
        // (M430); else a subtitle track overlays its cues (the MP4 M412 sibling,
        // M415). Only one text pad, so the explicit caption request wins.
        if let Some(cc) = cc {
            return build_cc_overlay(
                reg,
                sinks,
                byte_source(&probe.path, MkvProbe::ENCODING),
                probe.demux(),
                &av,
                video_idx,
                cc,
            )
            .map(Some);
        }
        if let Some(text) = subtitles.first() {
            return build_mkv_subtitle_overlay(reg, sinks, &probe.path, &probe.infos, text)
                .map(Some);
        }
    }
    // Audio tracks go through the convert/resample branch (not decoder -> sink
    // direct).
    build_av_fanout(
        reg,
        sinks,
        byte_source(&probe.path, MkvProbe::ENCODING),
        probe.demux(),
        &av,
    )
    .map(Some)
}

/// The lone-`fallbacksrc` URI fan-out hook for Matroska, the open-ported
/// sibling of [`mkv_playbin`]: the caller puts a `fallbackswitch` between each
/// port and its sink, so the hook stops at the demuxer. Declines the same URIs
/// [`mkv_playbin`] declines. A `#closed-captions=` fragment is stripped and
/// ignored: there is no overlay on this path.
#[cfg(feature = "std")]
pub fn mkv_uri_fanout(_reg: &Registry, uri: &str) -> Result<Option<UriFanout>, ParseError> {
    let (uri, _cc) = cc_request(uri);
    Ok(mkv_probe(&uri).map(|probe| probe.fanout()))
}

/// A `file://` MPEG-TS container probed into its forwardable streams: the path
/// its byte source reads, and one stream per PMT entry in port order.
#[cfg(feature = "std")]
struct TsProbe {
    path: alloc::string::String,
    infos: Vec<crate::tsdemux::TsStreamInfo>,
}

#[cfg(feature = "std")]
fn ts_demuxer_from_prefix(prefix: &[u8]) -> crate::mpegts::TsDemuxer {
    let mut demuxer = crate::mpegts::TsDemuxer::new();
    let mut splitter = crate::mpegts::TsPacketSplitter::new();
    splitter.push(prefix, &mut demuxer);
    splitter.finish(&mut demuxer);
    // the last PES unit has no next one to complete it, and a one-frame file has only that unit
    demuxer.flush();
    demuxer
}

/// Probe a `file://` URI as MPEG-TS. `None` for a non-`file://` URI, an
/// unreadable file, or a container with no PMT in the probed prefix.
#[cfg(feature = "std")]
fn ts_probe(uri: &str) -> Option<TsProbe> {
    let (path, prefix) = open_file_prefix(uri)?;
    let infos = crate::tsdemux::forwardable_streams(&mut ts_demuxer_from_prefix(&prefix));
    if infos.is_empty() {
        return None;
    }
    Some(TsProbe { path, infos })
}

#[cfg(feature = "std")]
impl TsProbe {
    const ENCODING: ByteStreamEncoding = ByteStreamEncoding::MpegTs;

    fn av(&self) -> Vec<UriFanoutPort> {
        self.infos
            .iter()
            .map(|i| uncropped_port(i.caps.clone(), i.video))
            .collect()
    }

    fn demux(&self) -> Box<dyn DynMultiOutputElement> {
        Box::new(crate::tsdemux::TsDemuxN::from_stream_infos(&self.infos))
    }

    fn fanout(&self) -> UriFanout {
        file_fanout(&self.path, Self::ENCODING, self.demux(), &self.av())
    }
}

/// The `playbin uri=X` auto-fan-out hook for MPEG-TS: probe a `file://`
/// transport stream's PMT, then assemble `FileSrc -> TsDemuxN -> {decode -> auto
/// sink}` with one branch per forwardable stream, the MPEG-TS sibling of
/// [`mkv_playbin`]. Declines (`Ok(None)`) for a non-`file://` URI, an unreadable
/// file, or a non-MPEG-TS container (no PMT in the probed prefix).
#[cfg(feature = "std")]
pub fn ts_playbin(
    reg: &Registry,
    sinks: &PlaybinSinks<'_>,
    uri: &str,
) -> Result<Option<Graph<GraphNode>>, ParseError> {
    ts_playbin_tracks(reg, sinks, uri, None)
}

#[cfg(feature = "std")]
fn ts_playbin_tracks(
    reg: &Registry,
    sinks: &PlaybinSinks<'_>,
    uri: &str,
    picker: Option<&mut tracks::TrackPicker>,
) -> Result<Option<Graph<GraphNode>>, ParseError> {
    let (uri, cc) = cc_request(uri);
    let Some(mut probe) = ts_probe(&uri) else {
        return Ok(None);
    };
    let mut cc = cc;
    if let Some(picker) = picker {
        cc = cc.filter(|_| picker.uses_uri_captions());
        probe
            .infos
            .retain(|info| picker.push(&info.caps, g2g_core::TagList::new(), true));
        picker.validate(&uri)?;
    }
    let av = probe.av();
    // An explicit `#closed-captions=` request overlays the in-SEI captions (M430);
    // MPEG-TS broadcast is the most common CEA-608 / 708 carrier.
    if let (Some(cc), Some(video_idx)) = (cc, probe.infos.iter().position(|i| i.video)) {
        return build_cc_overlay(
            reg,
            sinks,
            byte_source(&probe.path, TsProbe::ENCODING),
            probe.demux(),
            &av,
            video_idx,
            cc,
        )
        .map(Some);
    }
    build_av_fanout(
        reg,
        sinks,
        byte_source(&probe.path, TsProbe::ENCODING),
        probe.demux(),
        &av,
    )
    .map(Some)
}

/// The lone-`fallbacksrc` URI fan-out hook for MPEG-TS, the open-ported
/// sibling of [`ts_playbin`]. See [`mkv_uri_fanout`].
#[cfg(feature = "std")]
pub fn ts_uri_fanout(_reg: &Registry, uri: &str) -> Result<Option<UriFanout>, ParseError> {
    let (uri, _cc) = cc_request(uri);
    Ok(ts_probe(&uri).map(|probe| probe.fanout()))
}

/// Probe an MPEG program stream prefix into a parsed [`PsDemuxer`]. A program
/// stream announces nothing up front, so "what it carries" is whatever streams
/// the probe window has shown a packet of.
#[cfg(feature = "std")]
fn probe_ps(prefix: &[u8]) -> crate::psdemux::PsDemuxer {
    let mut demux = crate::psdemux::PsDemuxer::new();
    demux.push_data(prefix);
    demux
}

/// A `file://` MPEG program stream probed into what every consumer of it needs:
/// the path its byte source reads, the parsed demuxer (which also holds the
/// subpicture substreams and the sequence geometry), and the forwardable streams
/// in port order.
#[cfg(feature = "std")]
struct PsProbe {
    path: alloc::string::String,
    header: crate::psdemux::PsDemuxer,
    infos: Vec<crate::psdemux::PsStreamInfo>,
}

/// Probe a `file://` URI as an MPEG program stream. `None` for a non-`file://`
/// URI, an unreadable file, or one whose probe window showed no program stream
/// packet.
#[cfg(feature = "std")]
fn ps_probe(uri: &str) -> Option<PsProbe> {
    let (path, prefix) = open_file_prefix(uri)?;
    // psdemux resyncs on pack start codes that occur inside other containers' payloads
    if crate::typefind::sniff(&prefix).is_some_and(|encoding| encoding != PsProbe::ENCODING) {
        return None;
    }
    let header = probe_ps(&prefix);
    let infos = crate::psdemux::forwardable_streams(&header);
    if infos.is_empty() {
        return None;
    }
    Some(PsProbe {
        path,
        header,
        infos,
    })
}

#[cfg(feature = "std")]
impl PsProbe {
    const ENCODING: ByteStreamEncoding = ByteStreamEncoding::MpegPs;

    fn av(&self) -> Vec<UriFanoutPort> {
        self.infos
            .iter()
            .map(|i| uncropped_port(i.caps.clone(), i.video))
            .collect()
    }

    fn demux(&self) -> Box<dyn DynMultiOutputElement> {
        Box::new(
            crate::psdemux::PsDemuxN::new(self.infos.iter().map(|i| i.stream).collect())
                .with_selected_streams(self.infos.iter().map(|i| Some(i.elementary)).collect())
                .with_lpcm_caps(self.infos.iter().map(|i| &i.caps)),
        )
    }

    fn fanout(&self) -> UriFanout {
        file_fanout(&self.path, Self::ENCODING, self.demux(), &self.av())
    }
}

/// The `playbin uri=X` auto-fan-out hook for MPEG program streams: probe a
/// `file://` `.mpg` / `.vob`, then assemble `FileSrc -> PsDemuxN -> {decode -> auto
/// sink}` with one branch per forwardable stream, the program stream sibling of
/// [`ts_playbin`]. Declines (`Ok(None)`) for a non-`file://` URI, an unreadable
/// file, or one whose probe window showed no program stream packet. Subpicture
/// tracks are not auto-plugged (they are bitmap cues, not overlay text); they are
/// reachable through an explicit `d.text_0` pad on [`ps_demux_select`].
#[cfg(feature = "std")]
pub fn ps_playbin(
    reg: &Registry,
    sinks: &PlaybinSinks<'_>,
    uri: &str,
) -> Result<Option<Graph<GraphNode>>, ParseError> {
    ps_playbin_tracks(reg, sinks, uri, None)
}

#[cfg(feature = "std")]
fn ps_playbin_tracks(
    reg: &Registry,
    sinks: &PlaybinSinks<'_>,
    uri: &str,
    picker: Option<&mut tracks::TrackPicker>,
) -> Result<Option<Graph<GraphNode>>, ParseError> {
    let (uri, cc) = cc_request(uri);
    let Some(mut probe) = ps_probe(&uri) else {
        return Ok(None);
    };
    let mut subtitles = crate::psdemux::subpicture_streams(&probe.header);
    let geometry = probe.header.sequence();
    let mut cc = cc;
    if let Some(picker) = picker {
        cc = cc.filter(|_| picker.uses_uri_captions());
        probe
            .infos
            .retain(|info| picker.push(&info.caps, g2g_core::TagList::new(), true));
        let caps = Caps::SubPicture {
            format: g2g_core::SubPictureFormat::VobSub,
        };
        subtitles.retain(|_| {
            picker.push(
                &caps,
                g2g_core::TagList::new(),
                cc.is_none() && geometry.is_some(),
            )
        });
        picker.validate(&uri)?;
    }
    let av = probe.av();
    if let (Some(cc), Some(video_idx)) = (cc, probe.infos.iter().position(|i| i.video)) {
        return build_cc_overlay(
            reg,
            sinks,
            byte_source(&probe.path, PsProbe::ENCODING),
            probe.demux(),
            &av,
            video_idx,
            cc,
        )
        .map(Some);
    }
    // A disc with a subpicture track composites its cues over the video (M931).
    // The canvas needs the video's geometry, which the sequence header gives once
    // a video access unit has parsed; without it (or without a video track) the
    // plain A/V fan-out below plays the disc unsubtitled.
    if probe.infos.iter().any(|i| i.video) {
        if let Some((&subtitle, geometry)) = subtitles.first().zip(geometry) {
            return build_ps_subpicture_overlay(
                reg,
                sinks,
                &probe.path,
                &probe.infos,
                geometry,
                subtitle,
            )
            .map(Some);
        }
    }
    // Every video branch carries a `deinterlace mode=auto` (M935), so an
    // interlaced disc weaves from the decoder's own caps declaration rather
    // than the container probe deciding up front (the M932 mechanism).
    build_av_fanout(
        reg,
        sinks,
        byte_source(&probe.path, PsProbe::ENCODING),
        probe.demux(),
        &av,
    )
    .map(Some)
}

/// The lone-`fallbacksrc` URI fan-out hook for MPEG program streams, the
/// open-ported sibling of [`ps_playbin`]. See [`mkv_uri_fanout`]. Subpicture
/// tracks are left out: there is no overlay on this path.
#[cfg(feature = "std")]
pub fn ps_uri_fanout(_reg: &Registry, uri: &str) -> Result<Option<UriFanout>, ParseError> {
    let (uri, _cc) = cc_request(uri);
    Ok(ps_probe(&uri).map(|probe| probe.fanout()))
}

/// Build the DVD subpicture overlay graph: `FileSrc -> PsDemuxN ->
/// {video decode -> RGBA8 -> compositor.0, subpicture -> vobsubdec ->
/// compositor.1} -> NV12 -> auto video sink`, with the audio tracks fanning out
/// to their own sinks.
///
/// A DVD subpicture is a bitmap cue, not text, so it composites rather than
/// going through the `TextOverlayN` path an `S_TEXT` track uses: `vobsubdec`
/// paints each cue onto a full-frame transparent RGBA canvas and the compositor
/// blends it over the video. The canvas is the video's own geometry, read from
/// the sequence header the probe already parsed, so an NTSC disc composites at
/// 720x480 rather than the decoder's PAL default.
#[cfg(feature = "std")]
fn build_ps_subpicture_overlay(
    reg: &Registry,
    sinks: &PlaybinSinks<'_>,
    path: &str,
    infos: &[crate::psdemux::PsStreamInfo],
    geometry: crate::psdemux::SequenceHeader,
    subtitle: crate::psdemux::PsElementaryStream,
) -> Result<Graph<GraphNode>, ParseError> {
    use crate::compositor::{Compositor, CompositorPad};
    use crate::psdemux::{PsDemuxN, PsStream};
    use g2g_core::RawVideoFormat;

    let video_idx = infos
        .iter()
        .position(|i| i.video)
        .ok_or_else(|| ParseError::NoDecodeChain("subpicture overlay needs video".into()))?;

    // Demux ports: every A/V stream in discovery order, then the subpicture one.
    let mut ports: Vec<PsStream> = infos.iter().map(|i| i.stream).collect();
    ports.push(PsStream::SubPicture);
    let mut selected: Vec<_> = infos.iter().map(|i| Some(i.elementary)).collect();
    selected.push(Some(subtitle));
    let text_port = (ports.len() - 1) as u8;
    let port_count = ports.len() as u8;

    let mut graph: Graph<GraphNode> = Graph::new();
    let source = crate::filesrc::FileSrc::new(
        path,
        Caps::ByteStream {
            encoding: ByteStreamEncoding::MpegPs,
        },
    );
    let src = graph.add_source(GraphNodeRef::Source(Box::new(source)));
    let demux = graph.add_demux(
        GraphNodeRef::demux(
            PsDemuxN::new(ports)
                .with_selected_streams(selected)
                .with_lpcm_caps(infos.iter().map(|i| &i.caps))
                .with_video_geometry(geometry),
        ),
        port_count,
    );
    graph.link(src, demux.input()).map_err(ParseError::Graph)?;

    // The compositor runs at the video's own geometry and nominal rate: the cue
    // canvases `vobsubdec` paints are that size, so neither input is rescaled.
    let fps = (geometry.framerate_q16 >> 16).max(1);
    let overlay = graph.add_muxer(
        GraphNodeRef::muxer(
            Compositor::new(
                geometry.width,
                geometry.height,
                Vec::from([CompositorPad::at(0, 0), CompositorPad::at(0, 0)]),
            )
            .with_framerate(fps),
        ),
        2,
    );
    let to_rgba = graph.add_transform(GraphNodeRef::element(
        crate::videoconvert::VideoConvert::new(RawVideoFormat::Rgba8),
    ));
    let to_nv12 = graph.add_transform(GraphNodeRef::element(
        crate::videoconvert::VideoConvert::new(RawVideoFormat::Nv12),
    ));
    graph
        .link(to_rgba, overlay.input(0))
        .map_err(ParseError::Graph)?;
    graph
        .link(overlay.output(), to_nv12)
        .map_err(ParseError::Graph)?;
    let vsink = reg
        .make_element(sinks.video)
        .ok_or_else(|| ParseError::UnknownElement(sinks.video.to_string()))?;
    let vsnk = graph.add_sink(GraphNodeRef::Element(vsink));
    graph.link(to_nv12, vsnk).map_err(ParseError::Graph)?;

    // The subpicture port decodes to cue canvases, sized to the canvas the
    // demuxer's synthesized `.idx` declares. It reaches the overlay pad through
    // its own convert: the decoder's caps are only refined once that `.idx`
    // arrives, so the link negotiates on the placeholder otherwise.
    let dec = graph.add_transform(GraphNodeRef::element(
        crate::vobsubdec::VobSubDec::new().with_size(geometry.width, geometry.height),
    ));
    let cue_rgba = graph.add_transform(GraphNodeRef::element(
        crate::videoconvert::VideoConvert::new(RawVideoFormat::Rgba8),
    ));
    graph
        .link(demux.out(text_port), dec)
        .map_err(ParseError::Graph)?;
    graph.link(dec, cue_rgba).map_err(ParseError::Graph)?;
    graph
        .link(cue_rgba, overlay.input(1))
        .map_err(ParseError::Graph)?;

    for (i, info) in infos.iter().enumerate() {
        if i == video_idx {
            // Seed the decode chain with the sequence header's real geometry.
            // The demuxer's pad caps are a fixatable `Range` placeholder (it
            // cannot know the size until a video unit parses), and the solver
            // fixates a range at its minimum: the branch would negotiate 16x16
            // while the subpicture pad arrives at the real canvas size, and the
            // compositor rejects two inputs of different geometry. The probe has
            // already read the sequence header, so the builder states it.
            let video_caps = Caps::CompressedVideo {
                codec: g2g_core::VideoCodec::Mpeg2,
                width: g2g_core::Dim::Fixed(geometry.width),
                height: g2g_core::Dim::Fixed(geometry.height),
                framerate: g2g_core::Rate::Fixed(geometry.framerate_q16),
                colorimetry: g2g_core::Colorimetry::UNKNOWN,
                pixel_aspect: g2g_core::PixelAspect::Any,
                alignment: g2g_core::BitstreamAlignment::Unspecified,
            };
            // Deinterlace on the decoder's own planar output, before the RGBA
            // convert the compositor needs (M932; `auto` since M935, weaving
            // only when the decoder declares the stream interleaved).
            let head = deinterlace_into(&mut graph, to_rgba)?;
            reg.decodebin(
                &mut graph,
                demux.out(i as u8),
                head,
                &video_caps,
                &is_raw_video,
                PLAYBIN_MAX_DEPTH,
            )
            .map_err(|e| map_decode_err(&video_caps, e))?;
        } else {
            wire_audio_branch(reg, sinks, &mut graph, demux.out(i as u8), &info.caps)?;
        }
    }
    Ok(graph)
}

/// Probe a program stream file and build a [`PsDemuxN`](crate::psdemux::PsDemuxN)
/// with the requested streams + their caps. Shared by `mpegpsdemux`
/// demux-select and `decodebin` fan-out. Declines a non-program-stream file.
///
/// Unlike MPEG-TS, a program stream's subpicture tracks are selectable here: they
/// follow the A/V streams as `Text` kinds, so `d.text_0` resolves to the first
/// one (`resolve_pads`'s documented A/V-then-subtitle order).
#[cfg(feature = "std")]
fn ps_select(
    location: &str,
    select: impl FnOnce(&[PadKind]) -> Option<Vec<usize>>,
) -> Option<(Box<dyn DynMultiOutputElement>, Vec<Caps>)> {
    let prefix = read_prefix(location)?;
    let demux = probe_ps(&prefix);
    let infos = crate::psdemux::forwardable_streams(&demux);
    if infos.is_empty() {
        return None;
    }
    let mut kinds: Vec<PadKind> = infos
        .iter()
        .map(|i| {
            if i.video {
                PadKind::Video
            } else {
                PadKind::Audio
            }
        })
        .collect();
    let mut streams: Vec<crate::psdemux::PsStream> = infos.iter().map(|i| i.stream).collect();
    let mut selected: Vec<_> = infos.iter().map(|i| Some(i.elementary)).collect();
    let mut caps: Vec<Caps> = infos.iter().map(|i| i.caps.clone()).collect();
    // One port serves every subpicture substream (they share a selection), so a
    // single Text kind follows the A/V ones.
    if !crate::psdemux::subpicture_streams(&demux).is_empty() {
        kinds.push(PadKind::Text);
        streams.push(crate::psdemux::PsStream::SubPicture);
        selected.push(None);
        caps.push(Caps::SubPicture {
            format: g2g_core::SubPictureFormat::VobSub,
        });
    }
    let sel = select(&kinds)?;
    let ports: Vec<_> = sel.iter().map(|&i| streams[i]).collect();
    let selected: Vec<_> = sel.iter().map(|&i| selected[i]).collect();
    let caps: Vec<Caps> = sel.iter().map(|&i| caps[i].clone()).collect();
    Some((
        Box::new(
            crate::psdemux::PsDemuxN::new(ports)
                .with_selected_streams(selected)
                .with_lpcm_caps(&caps),
        ),
        caps,
    ))
}

/// `mpegpsdemux` explicit fan-out.
#[cfg(feature = "std")]
pub fn ps_demux_select(
    name: &str,
    location: &str,
    pads: &[PadRequest],
) -> Option<Box<dyn DynMultiOutputElement>> {
    (name == "mpegpsdemux")
        .then(|| ps_select(location, |kinds| resolve_pads(kinds, pads)).map(|(d, _)| d))
        .flatten()
}

/// `decodebin` fan-out over a program stream file: the demuxer + per-port
/// caps.
#[cfg(feature = "std")]
pub fn ps_decodebin_select(
    location: &str,
    caps: &Caps,
) -> Option<(Box<dyn DynMultiOutputElement>, Vec<UriFanoutPort>)> {
    if !is_container(caps, &[ByteStreamEncoding::MpegPs]) {
        return None;
    }
    ps_select(location, every_stream).map(|(demux, caps)| (demux, uncropped_ports(caps)))
}

#[cfg(feature = "std")]
struct MxfProbe {
    path: alloc::string::String,
    infos: Vec<crate::mxfdemux::MxfTrackInfo>,
}

// None for a non-file:// uri, an unreadable file, or one whose header partition names no track g2g forwards
#[cfg(feature = "std")]
fn mxf_probe(uri: &str) -> Option<MxfProbe> {
    let (path, prefix) = open_file_prefix(uri)?;
    let infos = crate::mxfdemux::forwardable_tracks(&prefix);
    (!infos.is_empty()).then_some(MxfProbe { path, infos })
}

#[cfg(feature = "std")]
impl MxfProbe {
    const ENCODING: ByteStreamEncoding = ByteStreamEncoding::Mxf;

    fn av(&self) -> Vec<UriFanoutPort> {
        self.infos
            .iter()
            .map(|info| uncropped_port(info.caps.clone(), info.video))
            .collect()
    }

    fn demux(&self) -> Box<dyn DynMultiOutputElement> {
        Box::new(crate::mxfdemux::MxfDemuxN::new(self.infos.clone()))
    }
}

#[cfg(feature = "std")]
pub fn mxf_uri_fanout(_reg: &Registry, uri: &str) -> Result<Option<UriFanout>, ParseError> {
    Ok(mxf_probe(uri)
        .map(|probe| file_fanout(&probe.path, MxfProbe::ENCODING, probe.demux(), &probe.av())))
}

#[cfg(feature = "std")]
pub fn decodebin_fanout_playbin(
    reg: &Registry,
    sinks: &PlaybinSinks<'_>,
    uri: &str,
) -> Result<Option<Graph<GraphNode>>, ParseError> {
    let Some((path, prefix)) = open_file_prefix(uri) else {
        return Ok(None);
    };
    let Some(caps) = crate::typefind::sniff_caps(&prefix) else {
        return Ok(None);
    };
    let Caps::ByteStream { encoding } = caps else {
        return Ok(None);
    };
    let Some((demux, ports)) = reg
        .decodebin_select_hooks()
        .iter()
        .find_map(|hook| hook(&path, &caps))
    else {
        return Ok(None);
    };
    build_av_fanout(reg, sinks, byte_source(&path, encoding), demux, &ports).map(Some)
}

#[cfg(feature = "std")]
fn mxf_select(
    location: &str,
    select: impl FnOnce(&[PadKind]) -> Option<Vec<usize>>,
) -> Option<(Box<dyn DynMultiOutputElement>, Vec<Caps>)> {
    let prefix = read_prefix(location)?;
    let infos = crate::mxfdemux::forwardable_tracks(&prefix);
    let kinds: Vec<PadKind> = infos
        .iter()
        .map(|info| match info.video {
            true => PadKind::Video,
            false => PadKind::Audio,
        })
        .collect();
    let selected = select(&kinds)?;
    let ports: Vec<_> = selected.iter().map(|&i| infos[i].clone()).collect();
    let caps = ports.iter().map(|port| port.caps.clone()).collect();
    Some((Box::new(crate::mxfdemux::MxfDemuxN::new(ports)), caps))
}

#[cfg(feature = "std")]
pub fn mxf_demux_select(
    name: &str,
    location: &str,
    pads: &[PadRequest],
) -> Option<Box<dyn DynMultiOutputElement>> {
    (name == "mxfdemux")
        .then(|| mxf_select(location, |kinds| resolve_pads(kinds, pads)).map(|(d, _)| d))
        .flatten()
}

#[cfg(feature = "std")]
pub fn mxf_decodebin_select(
    location: &str,
    caps: &Caps,
) -> Option<(Box<dyn DynMultiOutputElement>, Vec<UriFanoutPort>)> {
    if !is_container(caps, &[ByteStreamEncoding::Mxf]) {
        return None;
    }
    mxf_select(location, every_stream).map(|(demux, caps)| (demux, uncropped_ports(caps)))
}

#[cfg(feature = "std")]
pub fn mxf_primary_stream(location: &str, caps: &Caps) -> Option<ContainerStreams> {
    if !is_container(caps, &[ByteStreamEncoding::Mxf]) {
        return None;
    }
    let prefix = read_prefix(location)?;
    let mut infos = crate::mxfdemux::forwardable_tracks(&prefix);
    let unsupported = crate::mxfdemux::unsupported_essences(&prefix);
    if infos.is_empty() && unsupported.is_empty() {
        return None;
    }
    infos.sort_by_key(|info| !info.video);
    let streams = infos
        .into_iter()
        .map(|info| PrimaryStream {
            demux: "mxfdemux",
            props: pinned_stream_selection(
                info.stream_name(),
                "track-number",
                info.track_number().into(),
            ),
            caps: info.caps,
            has_clean_aperture: false,
            has_tile_grid: false,
            encrypted: false,
        })
        .collect();
    Some(ContainerStreams {
        streams,
        unsupported,
    })
}

/// Bare-`decodebin` primary-stream hook for MPEG program streams: the
/// program stream sibling of [`ts_primary_stream`]. An audio-only `.mpg` through
/// `filesrc ! decodebin` selects the demux's audio stream instead of failing on
/// the default video port.
#[cfg(feature = "std")]
pub fn ps_primary_stream(location: &str, caps: &Caps) -> Option<ContainerStreams> {
    if !matches!(
        caps,
        Caps::ByteStream {
            encoding: ByteStreamEncoding::MpegPs
        }
    ) {
        return None;
    }
    let prefix = read_prefix(location)?;
    let demux = probe_ps(&prefix);
    let mut infos = crate::psdemux::forwardable_streams(&demux);
    let unsupported = crate::psdemux::unsupported_codecs(&demux);
    if infos.is_empty() && unsupported.is_empty() {
        return None;
    }
    infos.sort_by_key(|i| !i.video);
    let streams = infos
        .into_iter()
        .map(|info| PrimaryStream {
            demux: "mpegpsdemux",
            props: pinned_stream_selection(
                crate::psdemux::ps_stream_to_str(info.stream),
                "stream-id",
                info.elementary.selection_id().into(),
            ),
            caps: info.caps,
            has_clean_aperture: false,
            has_tile_grid: false,
            encrypted: false,
        })
        .collect();
    Some(ContainerStreams {
        streams,
        unsupported: unsupported.into_iter().map(String::from).collect(),
    })
}

#[cfg(feature = "std")]
fn stream_selection(stream: &str) -> Vec<(alloc::string::String, alloc::string::String)> {
    alloc::vec![("stream".to_string(), stream.to_string())]
}

// `stream=` alone picks the first track of a codec, the container id picks the others
#[cfg(feature = "std")]
fn pinned_stream_selection(
    stream: &str,
    id_property: &str,
    id: u64,
) -> Vec<(alloc::string::String, alloc::string::String)> {
    let mut props = stream_selection(stream);
    props.push((id_property.to_string(), id.to_string()));
    props
}

/// Map a per-branch decode-chain failure to the text-parser error (the
/// [`decodebin`](Registry::decodebin) form): no chain quotes the unplugged input
/// caps, a link error wraps the graph error.
#[cfg(feature = "std")]
fn map_decode_err(input: &Caps, e: DecodebinError) -> ParseError {
    match e {
        DecodebinError::NoChain => ParseError::no_decode_chain(input),
        DecodebinError::Graph(e) => ParseError::Graph(e),
        _ => ParseError::no_decode_chain(input),
    }
}

/// Splice the subtitle-overlay subgraph onto a built demux, shared by every
/// container's `playbin` hook (MP4, MKV, TS). Given a `demux` whose
/// leading ports are the A/V tracks `av` (in port order, the first video one is
/// overlaid) and whose trailing `text_port` carries the chosen
/// subtitle track (caps `text_caps`): the video track decodes, converts to RGBA8,
/// and feeds a [`TextOverlayN`](crate::textoverlay::TextOverlayN) whose text pad is
/// fed by the subtitle track (linked straight in for a plain-UTF8 cue stream, via
/// `SubParse` for a structured cue format); the overlay output converts back to
/// NV12 for the auto video sink, and the other A/V tracks (audio) fan out to their
/// own auto sinks. The decoder is auto-plugged (codec-agnostic), but the
/// `videoconvert`s around the overlay are wired explicitly: they are caps-driven
/// `register_launch` elements outside the auto-plug pool, and the overlay requires
/// RGBA8 in / out while the display sink requires NV12.
///
/// A *bitmap*-subtitle track (DVD / DVB / PGS) takes the other overlay: its cues
/// are palette-indexed pixels with no text to render, so the port decodes to RGBA
/// cue canvases and a [`SubPictureOverlay`](crate::subpictureoverlay::SubPictureOverlay)
/// blends them onto the video.
#[cfg(feature = "std")]
fn wire_subtitle_overlay(
    reg: &Registry,
    sinks: &PlaybinSinks<'_>,
    graph: &mut Graph<GraphNode>,
    demux: g2g_core::graph::Demux,
    av: &[UriFanoutPort],
    text_port: u8,
    text_caps: &Caps,
) -> Result<(), ParseError> {
    let video_idx = av
        .iter()
        .position(|port| port.stream_type == StreamType::Video)
        .ok_or_else(|| ParseError::NoDecodeChain("subtitle overlay needs a video track".into()))?;
    if matches!(text_caps, Caps::SubPicture { .. }) {
        let decoder =
            subpicture_decoder(text_caps).ok_or_else(|| ParseError::no_decode_chain(text_caps))?;
        let overlay = wire_overlay_av(
            reg,
            sinks,
            graph,
            demux,
            av,
            video_idx,
            GraphNodeRef::muxer(crate::subpictureoverlay::SubPictureOverlay::new()),
        )?;
        let decoder = graph.add_transform(decoder);
        graph
            .link(demux.out(text_port), decoder)
            .map_err(ParseError::Graph)?;
        return graph
            .link(decoder, overlay.input(1))
            .map_err(ParseError::Graph);
    }
    let overlay = wire_overlay_av(
        reg,
        sinks,
        graph,
        demux,
        av,
        video_idx,
        GraphNodeRef::muxer(crate::textoverlay::TextOverlayN::new()),
    )?;
    // The text pad is fed from a port of the *same* demux (single-container case).
    link_text_into_overlay(graph, overlay, demux.out(text_port), text_caps)
}

/// The decoder that renders a bitmap-subtitle track's cues to RGBA canvases, or
/// `None` for caps that are not a subpicture stream.
#[cfg(feature = "std")]
fn subpicture_decoder(caps: &Caps) -> Option<GraphNode> {
    let Caps::SubPicture { format } = caps else {
        return None;
    };
    Some(match format {
        g2g_core::SubPictureFormat::VobSub => {
            GraphNodeRef::element(crate::vobsubdec::VobSubDec::new())
        }
        g2g_core::SubPictureFormat::DvbSub => {
            GraphNodeRef::element(crate::dvbsubdec::DvbSubDec::new())
        }
        g2g_core::SubPictureFormat::Pgs => GraphNodeRef::element(crate::pgsdec::PgsDec::new()),
        _ => return None,
    })
}

/// Build the video half of a subtitle overlay onto `demux`'s A/V ports around the
/// `overlay` muxer and return it (its `input(1)` is the still-open subtitle pad).
/// The video track (`av[video_idx]`) decodes and converts to RGBA8 into `overlay.video`;
/// the overlay output converts back to NV12 for the auto video sink; the other A/V
/// tracks fan out to their own auto sinks. The decoder is auto-plugged; the
/// `videoconvert`s are wired explicitly (caps-driven `register_launch` elements
/// outside the auto-plug pool, RGBA8 in/out vs the display sink's NV12). Shared by
/// the single-container [`wire_subtitle_overlay`] and the multi-source HLS builder,
/// which differ only in where the text pad is fed from.
/// Decode a compressed-audio demux port to an auto audio sink: the audio
/// analog of the video overlay's explicit `VideoConvert`s. The decoded PCM's
/// channel count and sample rate are only known once a frame decodes, but the
/// sink needs a fixed format at configure, so the branch is
/// `decode -> audioconvert(stereo) -> audioresample(48 kHz) -> audio sink`: the
/// converters absorb the stream's real params (learned via `CapsChanged`) and
/// always present 2ch / 48000 to the sink. The `audioconvert` / `audioresample`
/// are `register_launch` elements outside the auto-plug pool, so they are wired
/// explicitly (like the overlay's converters), while the decoder is auto-plugged.
// gstreamer's multiqueue holds 2 s per stream, and opus frames are 20 ms by default
#[cfg(feature = "std")]
const PLAYBIN_AUDIO_LINK_CAPACITY: usize = 2000 / 20;

#[cfg(feature = "std")]
fn wire_audio_branch(
    reg: &Registry,
    sinks: &PlaybinSinks<'_>,
    graph: &mut Graph<GraphNode>,
    src: impl Into<g2g_core::graph::PadId>,
    caps: &Caps,
) -> Result<(), ParseError> {
    let sink = reg
        .make_element(sinks.audio)
        .ok_or_else(|| ParseError::UnknownElement(sinks.audio.to_string()))?;
    let snk = graph.add_sink(GraphNodeRef::Element(sink));
    let resample = graph.add_transform(GraphNodeRef::element(
        crate::audioresample::AudioResample::new(48_000),
    ));
    let convert = graph.add_transform(GraphNodeRef::element(
        crate::audioconvert::AudioConvert::new(g2g_core::AudioFormat::PcmS16Le, 2),
    ));
    graph.link(convert, resample).map_err(ParseError::Graph)?;
    // video decoders with frame threads hold up to 32 pictures before the first one comes out
    graph
        .link_full(
            resample,
            snk,
            g2g_core::LinkPolicy::Block,
            Some(PLAYBIN_AUDIO_LINK_CAPACITY),
        )
        .map_err(ParseError::Graph)?;
    reg.decodebin(graph, src, convert, caps, &is_raw_audio, PLAYBIN_MAX_DEPTH)
        .map_err(|e| map_decode_err(caps, e))?;
    Ok(())
}

/// Build a plain (no-subtitle) A/V fan-out graph: `source -> demux -> { per-stream
/// branch }`, the non-overlay sibling of [`build_mkv_subtitle_overlay`]. Each video
/// track decodes straight to an auto video sink (the decoder is auto-plugged to the
/// sink's format, as `build_playbin_graph` does); each audio track goes through the
/// [`wire_audio_branch`] decode -> `audioconvert` -> `audioresample` chain so the
/// sink always sees a fixed PCM format while the converters absorb the stream's real
/// channels / rate. `av` lists each demux port's `(elementary caps, is_video)` in
/// port order. This replaces a `build_playbin_graph_with_source` call for the
/// audio-bearing containers: that g2g-core builder links a decoder straight to the
/// audio sink (no converter chain), since the plugin-side `audioconvert` /
/// `audioresample` are outside its element pool.
#[cfg(feature = "std")]
fn build_av_fanout(
    reg: &Registry,
    sinks: &PlaybinSinks<'_>,
    source: Box<dyn DynSourceLoop>,
    demux: Box<dyn DynMultiOutputElement>,
    av: &[UriFanoutPort],
) -> Result<Graph<GraphNode>, ParseError> {
    let mut graph: Graph<GraphNode> = Graph::new();
    let src = graph.add_source(GraphNodeRef::Source(source));
    let demux = graph.add_demux(GraphNodeRef::Demux(demux), av.len() as u8);
    graph.link(src, demux.input()).map_err(ParseError::Graph)?;
    wire_av_fanout(reg, sinks, &mut graph, demux, av)?;
    Ok(graph)
}

/// Wire each demux port of a plain A/V fan-out: video -> auto video sink
/// (auto-plugged decoder), audio -> [`wire_audio_branch`]. Shared by every
/// container's no-subtitle `playbin` hook (MKV / TS / MP4).
#[cfg(feature = "std")]
fn wire_av_fanout(
    reg: &Registry,
    sinks: &PlaybinSinks<'_>,
    graph: &mut Graph<GraphNode>,
    demux: g2g_core::graph::Demux,
    av: &[UriFanoutPort],
) -> Result<(), ParseError> {
    let ports: Vec<g2g_core::graph::PadId> = (0..av.len()).map(|i| demux.out(i as u8)).collect();
    wire_av_ports(reg, sinks, graph, &ports, av)
}

/// Wire one decode branch per producing pad: video to an auto video sink through
/// the auto-plugged decoder and the deinterlacer, audio through
/// [`wire_audio_branch`]. Takes the pads themselves rather than a demux, so a
/// terminal fan-out *source* (`rtspsrcn`, whose pads are its own) gets the same
/// branches a demux port does.
#[cfg(feature = "std")]
fn wire_av_ports(
    reg: &Registry,
    sinks: &PlaybinSinks<'_>,
    graph: &mut Graph<GraphNode>,
    ports: &[g2g_core::graph::PadId],
    av: &[UriFanoutPort],
) -> Result<(), ParseError> {
    for (i, port) in av.iter().enumerate() {
        let pad = ports[i];
        if port.stream_type == StreamType::Video {
            let sink = reg
                .make_element(sinks.video)
                .ok_or_else(|| ParseError::UnknownElement(sinks.video.to_string()))?;
            let vsnk = graph.add_sink(GraphNodeRef::Element(sink));
            let sink_target =
                reg.raw_video_target_for_sink(&port.caps, sinks.video, PLAYBIN_MAX_DEPTH);
            let after_deinterlace = if sink_target.is_some() {
                vsnk
            } else {
                let convert = reg
                    .make_element("videoconvert")
                    .ok_or_else(|| ParseError::UnknownElement("videoconvert".to_string()))?;
                let convert = graph.add_transform(GraphNodeRef::Element(convert));
                graph.link(convert, vsnk).map_err(ParseError::Graph)?;
                convert
            };
            let head = deinterlace_into(graph, after_deinterlace)?;
            let target = sink_target.as_deref().unwrap_or(&is_raw_video);
            reg.decodebin_port(graph, pad, head, port, target, PLAYBIN_MAX_DEPTH)
                .map_err(|e| map_decode_err(&port.caps, e))?;
        } else {
            wire_audio_branch(reg, sinks, graph, pad, &port.caps)?;
        }
    }
    Ok(())
}

/// Add a `deinterlace mode=auto` feeding `to` and return it, so the decode chain
/// plugs into the deinterlacer instead of directly into what follows. Every
/// playbin video branch gets one (gst parity with playbin's `deinterlace`
/// flag): under `auto` it weaves only when the decoder's caps declare
/// `Interlace::Interleaved` and forwards progressive frames untouched.
#[cfg(feature = "std")]
fn deinterlace_into(
    graph: &mut Graph<GraphNode>,
    to: g2g_core::graph::NodeId,
) -> Result<g2g_core::graph::NodeId, ParseError> {
    let node = graph.add_transform(GraphNodeRef::element(
        crate::deinterlace::Deinterlace::new().with_mode(crate::deinterlace::DeinterlaceMode::Auto),
    ));
    graph.link(node, to).map_err(ParseError::Graph)?;
    Ok(node)
}

#[cfg(feature = "std")]
fn wire_overlay_av(
    reg: &Registry,
    sinks: &PlaybinSinks<'_>,
    graph: &mut Graph<GraphNode>,
    demux: g2g_core::graph::Demux,
    av: &[UriFanoutPort],
    video_idx: usize,
    overlay: GraphNode,
) -> Result<g2g_core::graph::Muxer, ParseError> {
    use g2g_core::RawVideoFormat;

    let overlay = graph.add_muxer(overlay, 2);
    let to_rgba = graph.add_transform(GraphNodeRef::element(
        crate::videoconvert::VideoConvert::new(RawVideoFormat::Rgba8),
    ));
    let to_nv12 = graph.add_transform(GraphNodeRef::element(
        crate::videoconvert::VideoConvert::new(RawVideoFormat::Nv12),
    ));
    graph
        .link(to_rgba, overlay.input(0))
        .map_err(ParseError::Graph)?;
    graph
        .link(overlay.output(), to_nv12)
        .map_err(ParseError::Graph)?;
    let vsink = reg
        .make_element(sinks.video)
        .ok_or_else(|| ParseError::UnknownElement(sinks.video.to_string()))?;
    let vsnk = graph.add_sink(GraphNodeRef::Element(vsink));
    graph.link(to_nv12, vsnk).map_err(ParseError::Graph)?;

    // Each A/V track: the video one decodes into the overlay's RGBA8 convert
    // (through the auto deinterlacer, M935), the rest fan out to their own auto
    // sinks through the audio decode/convert chain.
    for (i, port) in av.iter().enumerate() {
        if i == video_idx {
            let head = deinterlace_into(graph, to_rgba)?;
            reg.decodebin_port(
                graph,
                demux.out(i as u8),
                head,
                port,
                &is_raw_video,
                PLAYBIN_MAX_DEPTH,
            )
            .map_err(|e| map_decode_err(&port.caps, e))?;
        } else {
            wire_audio_branch(reg, sinks, graph, demux.out(i as u8), &port.caps)?;
        }
    }
    Ok(overlay)
}

/// Build a closed-caption overlay graph: `source -> demux -> {video tee}`,
/// where the compressed video is teed so one copy decodes for display and the
/// other feeds a [`CcExtract`](crate::ccextract::CcExtract). The CcExtract output
/// (timed `Text{Utf8}` cues) drives the same `TextOverlayN` text pad a subtitle
/// track would, so embedded CEA-608 / CEA-708 captions render onto the video.
/// `av` lists each demux port's `(elementary caps, is_video)`; the video track is
/// at `video_idx`. Generic over the demux element, like [`build_av_fanout`].
#[cfg(feature = "std")]
fn build_cc_overlay(
    reg: &Registry,
    sinks: &PlaybinSinks<'_>,
    source: Box<dyn DynSourceLoop>,
    demux: Box<dyn DynMultiOutputElement>,
    av: &[UriFanoutPort],
    video_idx: usize,
    cc: crate::ccextract::CcSource,
) -> Result<Graph<GraphNode>, ParseError> {
    let mut graph: Graph<GraphNode> = Graph::new();
    let src = graph.add_source(GraphNodeRef::Source(source));
    let demux = graph.add_demux(GraphNodeRef::Demux(demux), av.len() as u8);
    graph.link(src, demux.input()).map_err(ParseError::Graph)?;
    wire_cc_overlay(reg, sinks, &mut graph, demux, av, video_idx, cc)?;
    Ok(graph)
}

/// Wire the closed-caption overlay onto a built demux (the shared core of
/// [`build_cc_overlay`]). The video port feeds a [`Tee`](g2g_core::graph::Tee):
/// branch 0 is the display chain (`decode -> RGBA8 convert -> overlay -> NV12
/// convert -> auto video sink`, the [`wire_overlay_av`] shape), branch 1 reframes
/// the compressed video to access units (so a TS PES does not split an SEI NAL)
/// and runs `CcExtract` into the overlay's text pad. Audio tracks fan out through
/// the [`wire_audio_branch`] decode chain.
#[cfg(feature = "std")]
fn wire_cc_overlay(
    reg: &Registry,
    sinks: &PlaybinSinks<'_>,
    graph: &mut Graph<GraphNode>,
    demux: g2g_core::graph::Demux,
    av: &[UriFanoutPort],
    video_idx: usize,
    cc: crate::ccextract::CcSource,
) -> Result<(), ParseError> {
    use g2g_core::RawVideoFormat;

    let overlay = graph.add_muxer(
        GraphNodeRef::muxer(crate::textoverlay::TextOverlayN::new()),
        2,
    );
    let to_rgba = graph.add_transform(GraphNodeRef::element(
        crate::videoconvert::VideoConvert::new(RawVideoFormat::Rgba8),
    ));
    let to_nv12 = graph.add_transform(GraphNodeRef::element(
        crate::videoconvert::VideoConvert::new(RawVideoFormat::Nv12),
    ));
    graph
        .link(to_rgba, overlay.input(0))
        .map_err(ParseError::Graph)?;
    graph
        .link(overlay.output(), to_nv12)
        .map_err(ParseError::Graph)?;
    let vsink = reg
        .make_element(sinks.video)
        .ok_or_else(|| ParseError::UnknownElement(sinks.video.to_string()))?;
    let vsnk = graph.add_sink(GraphNodeRef::Element(vsink));
    graph.link(to_nv12, vsnk).map_err(ParseError::Graph)?;

    let video = &av[video_idx];
    let video_caps = &video.caps;
    // Tee the compressed video: branch 0 decodes for display (through the auto
    // deinterlacer, M935), branch 1 captions.
    let tee = graph.add_tee(2);
    graph
        .link(demux.out(video_idx as u8), tee.input())
        .map_err(ParseError::Graph)?;
    let display_head = deinterlace_into(graph, to_rgba)?;
    reg.decodebin_port(
        graph,
        tee.out(0),
        display_head,
        video,
        &is_raw_video,
        PLAYBIN_MAX_DEPTH,
    )
    .map_err(|e| map_decode_err(video_caps, e))?;

    // Caption branch: CcExtract (compressed video in, Text{Utf8} cues out) feeds
    // the overlay text pad, fed in turn by a re-framing parser when the codec has
    // one (the same parser `decodebin` auto-plugs before the decoder).
    let cc_in = graph.add_transform(GraphNodeRef::element(
        crate::ccextract::CcExtract::for_source(cc),
    ));
    graph
        .link(cc_in, overlay.input(1))
        .map_err(ParseError::Graph)?;
    let cc_head = match video_caps {
        Caps::CompressedVideo {
            codec: g2g_core::VideoCodec::H264,
            ..
        } => {
            let p = graph.add_transform(GraphNodeRef::element(
                crate::h264parse::H264Parse::reframing(),
            ));
            graph.link(p, cc_in).map_err(ParseError::Graph)?;
            p
        }
        Caps::CompressedVideo {
            codec: g2g_core::VideoCodec::H265,
            ..
        } => {
            let p = graph.add_transform(GraphNodeRef::element(
                crate::h265parse::H265Parse::reframing(),
            ));
            graph.link(p, cc_in).map_err(ParseError::Graph)?;
            p
        }
        _ => cc_in,
    };
    graph.link(tee.out(1), cc_head).map_err(ParseError::Graph)?;

    // Audio / other tracks fan out to their own sinks.
    for (i, port) in av.iter().enumerate() {
        if i != video_idx {
            wire_audio_branch(reg, sinks, graph, demux.out(i as u8), &port.caps)?;
        }
    }
    Ok(())
}

/// Feed a subtitle stream into the overlay's text pad (`overlay.input(1)`). A
/// plain-UTF8 cue stream (MP4 `tx3g`, MKV `S_TEXT/UTF8`) links straight in; a
/// structured format (SRT / WebVTT / SSA / TTML, e.g. an HLS WebVTT rendition)
/// parses to timed UTF-8 cues via `SubParse` first. `text_src` is the pad producing
/// `text_caps` (a demux port, or an HLS subtitle source's output).
#[cfg(feature = "std")]
fn link_text_into_overlay(
    graph: &mut Graph<GraphNode>,
    overlay: g2g_core::graph::Muxer,
    text_src: g2g_core::graph::PadId,
    text_caps: &Caps,
) -> Result<(), ParseError> {
    let text_in: g2g_core::graph::PadId = match text_caps {
        Caps::Text {
            format: g2g_core::TextFormat::Utf8,
        } => overlay.input(1),
        _ => {
            let sub = graph.add_transform(GraphNodeRef::element(crate::subparse::SubParse::new()));
            graph
                .link(sub, overlay.input(1))
                .map_err(ParseError::Graph)?;
            sub.into()
        }
    };
    graph.link(text_src, text_in).map_err(ParseError::Graph)?;
    Ok(())
}

/// Assemble the subtitle-overlay MP4 graph: `FileSrc -> Mp4DemuxN -> {video:
/// decode -> overlay; text: -> overlay} -> sink`. `av` carries the A/V tracks (in
/// `moov` order, the demux's leading ports) and `text` the chosen subtitle track
/// (the trailing port); `av` must contain a video track. The overlay wiring is the
/// shared [`wire_subtitle_overlay`].
#[cfg(feature = "std")]
fn build_mp4_subtitle_overlay(
    reg: &Registry,
    sinks: &PlaybinSinks<'_>,
    probe: &Mp4Probe,
    text: &crate::mp4demuxn::Mp4StreamInfo,
) -> Result<Graph<GraphNode>, ParseError> {
    use crate::mp4demuxn::{Mp4DemuxN, Mp4Port};

    let path = probe.path.as_str();
    let av = probe.infos.as_slice();

    // Demux ports: every A/V track (in moov order) then the subtitle track.
    let mut demux_ports: Vec<Mp4Port> = av
        .iter()
        .map(|i| Mp4Port {
            track_id: i.track_id,
            caps: i.caps.clone(),
        })
        .collect();
    demux_ports.push(Mp4Port {
        track_id: text.track_id,
        caps: text.caps.clone(),
    });
    let text_port = (demux_ports.len() - 1) as u8;
    let outputs = demux_ports.len() as u8;

    let mut graph: Graph<GraphNode> = Graph::new();
    let source = crate::filesrc::FileSrc::new(
        path,
        Caps::ByteStream {
            encoding: ByteStreamEncoding::IsoBmff,
        },
    );
    let src = graph.add_source(GraphNodeRef::source(source));
    let demux = graph.add_demux(GraphNodeRef::demux(Mp4DemuxN::new(demux_ports)), outputs);
    graph.link(src, demux.input()).map_err(ParseError::Graph)?;

    wire_subtitle_overlay(
        reg,
        sinks,
        &mut graph,
        demux,
        &probe.av(),
        text_port,
        &text.caps,
    )?;
    Ok(graph)
}

/// Assemble the subtitle-overlay Matroska graph: the MKV sibling of
/// [`build_mp4_subtitle_overlay`]. `FileSrc -> MkvDemuxN -> {video: decode ->
/// overlay; text: -> overlay} -> sink`, with one trailing demux port for the chosen
/// subtitle track. `av` must contain a video track. Shares [`wire_subtitle_overlay`].
#[cfg(feature = "std")]
fn build_mkv_subtitle_overlay(
    reg: &Registry,
    sinks: &PlaybinSinks<'_>,
    path: &str,
    av: &[crate::mkvdemux::MkvStreamInfo],
    text: &crate::mkvdemux::MkvStreamInfo,
) -> Result<Graph<GraphNode>, ParseError> {
    use crate::mkvdemux::MkvDemuxN;

    // Demux ports (selected streams): every A/V stream (in track order) then the
    // subtitle stream.
    let mut stream_ports = av.to_vec();
    stream_ports.push(text.clone());
    let text_port = (stream_ports.len() - 1) as u8;
    let outputs = stream_ports.len() as u8;

    let mut graph: Graph<GraphNode> = Graph::new();
    let source = crate::filesrc::FileSrc::new(
        path,
        Caps::ByteStream {
            encoding: ByteStreamEncoding::Matroska,
        },
    );
    let src = graph.add_source(GraphNodeRef::source(source));
    let demux = graph.add_demux(
        GraphNodeRef::demux(MkvDemuxN::from_stream_infos(&stream_ports)),
        outputs,
    );
    graph.link(src, demux.input()).map_err(ParseError::Graph)?;

    let av_caps: Vec<UriFanoutPort> = av
        .iter()
        .map(|i| uncropped_port(i.caps.clone(), i.video))
        .collect();
    wire_subtitle_overlay(
        reg, sinks, &mut graph, demux, &av_caps, text_port, &text.caps,
    )?;
    Ok(graph)
}

/// A `file://` ISO-BMFF container probed into its forwardable tracks: the path
/// its byte source reads, the `moov` box (which also holds the subtitle
/// tracks), and one track per `moov` entry in port order.
#[cfg(feature = "std")]
struct Mp4Probe {
    path: alloc::string::String,
    moov: Vec<u8>,
    infos: Vec<crate::mp4demuxn::Mp4StreamInfo>,
}

/// Probe a `file://` URI as ISO-BMFF. `None` for a non-`file://` URI, an
/// unreadable file, or a container with no readable `moov`.
#[cfg(feature = "std")]
fn mp4_probe(uri: &str) -> Option<Mp4Probe> {
    let path = file_uri_path(uri)?;
    let moov = read_mp4_top_level_box(&path, b"moov")?;
    let infos = crate::mp4demuxn::forwardable_streams(&moov);
    if infos.is_empty() {
        return None;
    }
    Some(Mp4Probe { path, moov, infos })
}

#[cfg(feature = "std")]
impl Mp4Probe {
    const ENCODING: ByteStreamEncoding = ByteStreamEncoding::IsoBmff;

    fn av(&self) -> Vec<UriFanoutPort> {
        mp4_ports(&self.path, &self.moov, &self.infos)
    }

    fn demux(&self) -> Box<dyn DynMultiOutputElement> {
        Box::new(crate::mp4demuxn::Mp4DemuxN::new(
            self.infos
                .iter()
                .map(|i| crate::mp4demuxn::Mp4Port {
                    track_id: i.track_id,
                    caps: i.caps.clone(),
                })
                .collect(),
        ))
    }

    fn fanout(&self) -> UriFanout {
        file_fanout(&self.path, Self::ENCODING, self.demux(), &self.av())
    }
}

/// The `playbin uri=X` auto-fan-out hook for fragmented MP4 / CMAF: probe
/// a `file://` ISO-BMFF container's `moov`, then assemble `FileSrc -> Mp4DemuxN ->
/// {decode -> auto sink}` with one branch per forwardable track, the MP4 sibling
/// of [`mkv_playbin`] / [`ts_playbin`]. When the file also carries a subtitle
/// track and a video track, the video branch routes through a `TextOverlayN` fed
/// by the subtitle track (`build_mp4_subtitle_overlay`) so the subtitles
/// render on screen. Declines (`Ok(None)`) for a non-`file://` URI, an unreadable
/// file, or a container with no readable `moov` (a non-MP4).
#[cfg(feature = "std")]
pub fn mp4_playbin(
    reg: &Registry,
    sinks: &PlaybinSinks<'_>,
    uri: &str,
) -> Result<Option<Graph<GraphNode>>, ParseError> {
    mp4_playbin_tracks(reg, sinks, uri, None)
}

#[cfg(feature = "std")]
fn mp4_playbin_tracks(
    reg: &Registry,
    sinks: &PlaybinSinks<'_>,
    uri: &str,
    picker: Option<&mut tracks::TrackPicker>,
) -> Result<Option<Graph<GraphNode>>, ParseError> {
    let (uri, cc) = cc_request(uri);
    let Some(mut probe) = mp4_probe(&uri) else {
        return Ok(None);
    };
    let mut subtitles = crate::mp4demuxn::subtitle_streams(&probe.moov);
    let mut cc = cc;
    if let Some(picker) = picker {
        cc = cc.filter(|_| picker.uses_uri_captions());
        let tracks = crate::fmp4::parse_all_tracks(&probe.moov).unwrap_or_default();
        let select =
            |info: &crate::mp4demuxn::Mp4StreamInfo, picker: &mut tracks::TrackPicker, eligible| {
                let track = tracks.iter().find(|track| track.track_id == info.track_id);
                let (caps, tags) = track.map_or_else(
                    || (info.caps.clone(), g2g_core::TagList::new()),
                    |track| (crate::mp4demuxn::real_caps(&track.kind), track.tags.clone()),
                );
                picker.push(&caps, tags, eligible)
            };
        probe.infos.retain(|info| select(info, picker, true));
        subtitles.retain(|info| select(info, picker, cc.is_none()));
        picker.validate(&uri)?;
    }
    let av = probe.av();
    if let Some(video_idx) = probe.infos.iter().position(|i| i.video) {
        // An explicit `#closed-captions=` request overlays the in-SEI captions
        // (M430); else a subtitle track overlays its cues (M412). One text pad, so
        // the explicit caption request wins.
        if let Some(cc) = cc {
            return build_cc_overlay(
                reg,
                sinks,
                byte_source(&probe.path, Mp4Probe::ENCODING),
                probe.demux(),
                &av,
                video_idx,
                cc,
            )
            .map(Some);
        }
        if let Some(text) = subtitles.first() {
            return build_mp4_subtitle_overlay(reg, sinks, &probe, text).map(Some);
        }
    }
    build_av_fanout(
        reg,
        sinks,
        byte_source(&probe.path, Mp4Probe::ENCODING),
        probe.demux(),
        &av,
    )
    .map(Some)
}

/// The lone-`fallbacksrc` URI fan-out hook for ISO-BMFF, the open-ported
/// sibling of [`mp4_playbin`]. See [`mkv_uri_fanout`].
#[cfg(feature = "std")]
pub fn mp4_uri_fanout(_reg: &Registry, uri: &str) -> Result<Option<UriFanout>, ParseError> {
    let (uri, _cc) = cc_request(uri);
    Ok(mp4_probe(&uri).map(|probe| probe.fanout()))
}

// ---- Explicit-demux fan-out hooks (M476) --------------------------------
//
// The `matroskademux name=d  d.video_0 ! ...  d.audio_0 ! ...` path: unlike the
// lone `playbin`, the demux sits inside a user-authored line, so the hook does not
// build a whole graph. It probes the upstream file, maps each pad request to a
// forwardable stream, and returns the multi-output demuxer with one port per pad
// (in reference order); the core parser wires the user's branches to the ports.

/// Read up to the probe limit from a plain file path (the demux hook receives a
/// `filesrc location=`, a bare path, not a `file://` URI).
#[cfg(feature = "std")]
pub(crate) fn read_prefix(path: &str) -> Option<Vec<u8>> {
    use std::io::Read;
    let mut prefix = Vec::new();
    let f = std::fs::File::open(path).ok()?;
    f.take(PLAYBIN_PROBE_BYTES).read_to_end(&mut prefix).ok()?;
    Some(prefix)
}

#[cfg(feature = "std")]
const MP4_BOX_SIZE_BYTES: usize = 4;
#[cfg(feature = "std")]
const MP4_BOX_HEADER_BYTES: usize = 8;
#[cfg(feature = "std")]
const MP4_LARGE_SIZE_BYTES: usize = 8;
#[cfg(feature = "std")]
const MP4_LARGE_SIZE_MARKER: u32 = 1;
#[cfg(feature = "std")]
const MP4_SIZE_TO_END_MARKER: u32 = 0;
#[cfg(feature = "std")]
const MP4_MAX_TOP_LEVEL_BOXES: usize = 1024;

// Seeks box to box so a `moov` after a large `mdat` is found without reading the `mdat`.
#[cfg(feature = "std")]
pub(crate) fn read_mp4_top_level_box(path: &str, wanted: &[u8; 4]) -> Option<Vec<u8>> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = std::fs::File::open(path).ok()?;
    let file_len = file.metadata().ok()?.len();
    let mut offset = 0u64;
    for _ in 0..MP4_MAX_TOP_LEVEL_BOXES {
        let mut header = [0u8; MP4_BOX_HEADER_BYTES];
        file.seek(SeekFrom::Start(offset)).ok()?;
        file.read_exact(&mut header).ok()?;
        let (size_field, kind) = header.split_at(MP4_BOX_SIZE_BYTES);
        let size = match u32::from_be_bytes(size_field.try_into().ok()?) {
            MP4_LARGE_SIZE_MARKER => {
                let mut large_size = [0u8; MP4_LARGE_SIZE_BYTES];
                file.read_exact(&mut large_size).ok()?;
                u64::from_be_bytes(large_size)
            }
            MP4_SIZE_TO_END_MARKER => file_len.checked_sub(offset)?,
            size => u64::from(size),
        };
        if size < MP4_BOX_HEADER_BYTES as u64 {
            return None;
        }
        let end = offset.checked_add(size).filter(|&end| end <= file_len)?;
        if kind == wanted {
            if size > PLAYBIN_PROBE_BYTES {
                return None;
            }
            file.seek(SeekFrom::Start(offset)).ok()?;
            let mut moov = Vec::new();
            file.take(size).read_to_end(&mut moov).ok()?;
            return Some(moov);
        }
        offset = end;
    }
    None
}

/// Resolve each output-pad request to a selectable-stream index,
/// given the per-stream kind in selection order (A/V streams first, then subtitle
/// streams). `video_k` picks the k-th video stream, `audio_k` the k-th audio,
/// `text_k` / `subtitle_k` the k-th subtitle, `src_k` / a bare `d.` the k-th stream
/// overall. `None` if any request is unsatisfiable (out of range, or a text pad on
/// a container with no subtitle track), declining the whole hook.
#[cfg(feature = "std")]
fn resolve_pads(kinds: &[PadKind], pads: &[PadRequest]) -> Option<Vec<usize>> {
    pads.iter()
        .map(|req| match req.kind {
            PadKind::Any => (req.index < kinds.len()).then_some(req.index),
            want => kinds
                .iter()
                .enumerate()
                .filter(|(_, k)| **k == want)
                .nth(req.index)
                .map(|(i, _)| i),
        })
        .collect()
}

#[cfg(feature = "std")]
fn every_stream(kinds: &[PadKind]) -> Option<Vec<usize>> {
    Some((0..kinds.len()).collect())
}

/// Probe a Matroska file and build a [`MkvDemuxN`](crate::mkvdemux::MkvDemuxN) with
/// one port per pad request, returning the demuxer plus each selected port's
/// elementary caps. Shared by `matroskademux` demux-select (drops the
/// caps) and `decodebin` fan-out (keeps them to auto-plug a decoder per port).
/// Declines a non-Matroska file or an unsatisfiable request.
#[cfg(feature = "std")]
fn mkv_select(
    location: &str,
    select: impl FnOnce(&[PadKind]) -> Option<Vec<usize>>,
) -> Option<(Box<dyn DynMultiOutputElement>, Vec<Caps>)> {
    let prefix = read_prefix(location)?;
    let mut demux = crate::matroska::MatroskaDemuxer::new();
    demux.push_data(&prefix);
    // Selection order: A/V streams first, then subtitle streams (M477), so a
    // `d.text_0` request maps to the container's subtitle track. `MkvDemuxN`
    // de-frames a selected subtitle block to `Text{Utf8}` on its port.
    let mut infos = crate::mkvdemux::forwardable_streams(&demux);
    let mut kinds: Vec<PadKind> = infos
        .iter()
        .map(|i| {
            if i.video {
                PadKind::Video
            } else {
                PadKind::Audio
            }
        })
        .collect();
    for text in crate::mkvdemux::subtitle_streams(&demux) {
        kinds.push(PadKind::Text);
        infos.push(text);
    }
    if infos.is_empty() {
        return None;
    }
    let sel = select(&kinds)?;
    let selected: Vec<_> = sel.iter().map(|&i| infos[i].clone()).collect();
    let caps: Vec<Caps> = selected.iter().map(|info| info.caps.clone()).collect();
    Some((
        Box::new(crate::mkvdemux::MkvDemuxN::from_stream_infos(&selected)),
        caps,
    ))
}

/// `matroskademux` explicit fan-out: build the multi-output demuxer,
/// dropping the per-port caps (each branch names its own decode chain).
#[cfg(feature = "std")]
pub fn mkv_demux_select(
    name: &str,
    location: &str,
    pads: &[PadRequest],
) -> Option<Box<dyn DynMultiOutputElement>> {
    (name == "matroskademux")
        .then(|| mkv_select(location, |kinds| resolve_pads(kinds, pads)).map(|(d, _)| d))
        .flatten()
}

/// `decodebin` fan-out over a Matroska file: the demuxer + per-port caps.
#[cfg(feature = "std")]
pub fn mkv_decodebin_select(
    location: &str,
    caps: &Caps,
) -> Option<(Box<dyn DynMultiOutputElement>, Vec<UriFanoutPort>)> {
    if !is_container(caps, &[ByteStreamEncoding::Matroska]) {
        return None;
    }
    mkv_select(location, every_stream).map(|(demux, caps)| (demux, uncropped_ports(caps)))
}

/// The `oggdemux stream=` name of an Ogg mapping g2g reads, or `None` for one
/// it does not. The one place the readable set is written: a port on any other
/// mapping would negotiate caps no decoder can take.
#[cfg(feature = "std")]
fn ogg_mapping(codec: crate::ogg::OggCodec) -> Option<&'static str> {
    match codec {
        crate::ogg::OggCodec::Opus => Some("opus"),
        crate::ogg::OggCodec::Vorbis => Some("vorbis"),
        crate::ogg::OggCodec::Flac => Some("flac"),
        crate::ogg::OggCodec::Vp8 => Some("vp8"),
        crate::ogg::OggCodec::Theora => Some("theora"),
        _ => None,
    }
}

/// One readable Ogg logical bitstream: the demuxer port that carries it and the
/// elementary caps that port emits.
#[cfg(feature = "std")]
struct OggStream {
    port: crate::oggdemux::OggPort,
    caps: Caps,
}

#[cfg(feature = "std")]
impl OggStream {
    fn is_video(&self) -> bool {
        matches!(self.caps, Caps::CompressedVideo { .. })
    }
}

/// The readable Ogg logical bitstreams of a probed file, in beginning-of-stream
/// order.
#[cfg(feature = "std")]
fn forwardable_ogg_streams(demux: &crate::ogg::OggDemuxer) -> Vec<OggStream> {
    demux
        .streams()
        .iter()
        .enumerate()
        .filter_map(|(slot, stream)| {
            let info = stream.info()?;
            ogg_mapping(info.codec)?;
            Some(OggStream {
                port: crate::oggdemux::OggPort::new(slot, info.codec),
                caps: crate::oggdemux::concrete_caps(stream)?,
            })
        })
        .collect()
}

/// A `file://` Ogg container probed into what its consumers need: the path its
/// byte source reads, and its readable logical bitstreams in port order.
#[cfg(feature = "std")]
struct OggProbe {
    path: alloc::string::String,
    streams: Vec<OggStream>,
}

/// Probe a `file://` URI as Ogg. `None` for a non-`file://` URI, an unreadable
/// file, or one with no readable logical bitstream.
#[cfg(feature = "std")]
fn ogg_probe(uri: &str) -> Option<OggProbe> {
    let (path, prefix) = open_file_prefix(uri)?;
    let mut demux = crate::ogg::OggDemuxer::new();
    demux.push_data(&prefix);
    let streams = forwardable_ogg_streams(&demux);
    if streams.is_empty() {
        return None;
    }
    Some(OggProbe { path, streams })
}

#[cfg(feature = "std")]
impl OggProbe {
    const ENCODING: ByteStreamEncoding = ByteStreamEncoding::Ogg;

    fn fanout(&self) -> UriFanout {
        use g2g_core::MultiOutputElement;
        let demux = crate::oggdemux::OggDemuxN::new(self.streams.iter().map(|s| s.port).collect());
        // A port's caps are what the demuxer declares on it, not the concrete
        // channels and rate the probe read: the decode chain is plugged against
        // the declaration, and the header's real shape arrives at runtime as the
        // port's `CapsChanged`.
        let av: Vec<UriFanoutPort> = self
            .streams
            .iter()
            .enumerate()
            .map(|(port, stream)| {
                let caps = MultiOutputElement::port_output_caps(&demux, port)
                    .expect("the demuxer has a port per stream");
                uncropped_port(caps, stream.is_video())
            })
            .collect();
        file_fanout(&self.path, Self::ENCODING, Box::new(demux), &av)
    }
}

/// The lone-`fallbacksrc` URI fan-out hook for Ogg: a grouped Ogg file's
/// logical bitstreams each get their own decode chain, `fallbackswitch` and
/// sink. Several audio streams in one Ogg file are ordinary, so this is the hook
/// that needs the fan-out's several-ports-of-one-kind support; a single-stream Ogg
/// file reports one port, which does not fan out, and falls through to
/// [`audio_playbin`]'s single-stream shape.
///
/// Declines (`Ok(None)`) a non-`file://` URI, an unreadable file, and a file with
/// no readable logical bitstream.
#[cfg(feature = "std")]
pub fn ogg_uri_fanout(_reg: &Registry, uri: &str) -> Result<Option<UriFanout>, ParseError> {
    Ok(ogg_probe(uri).map(|probe| probe.fanout()))
}

/// `decodebin` fan-out over an Ogg file: the demuxer + per-port caps.
#[cfg(feature = "std")]
pub fn ogg_decodebin_select(
    location: &str,
    caps: &Caps,
) -> Option<(Box<dyn DynMultiOutputElement>, Vec<UriFanoutPort>)> {
    if !is_container(caps, &[ByteStreamEncoding::Ogg]) {
        return None;
    }
    ogg_select(location, every_stream).map(|(demux, caps)| (demux, uncropped_ports(caps)))
}

/// Probe an Ogg file and build an [`OggDemuxN`](crate::oggdemux::OggDemuxN) with
/// one port per selected stream, plus the per-port caps the `decodebin`
/// fan-out plugs a decoder from. `audio_k` / `video_k` (or a bare `d.`)
/// picks the k-th logical bitstream of that kind in the grouped file. Declines
/// a non-Ogg file or an unsatisfiable request.
#[cfg(feature = "std")]
fn ogg_select(
    location: &str,
    select: impl FnOnce(&[PadKind]) -> Option<Vec<usize>>,
) -> Option<(Box<dyn DynMultiOutputElement>, Vec<Caps>)> {
    let prefix = read_prefix(location)?;
    let mut demux = crate::ogg::OggDemuxer::new();
    demux.push_data(&prefix);
    let streams = forwardable_ogg_streams(&demux);
    if streams.is_empty() {
        return None;
    }
    let kinds: Vec<PadKind> = streams
        .iter()
        .map(|s| {
            if s.is_video() {
                PadKind::Video
            } else {
                PadKind::Audio
            }
        })
        .collect();
    let sel = select(&kinds)?;
    let ports = sel.iter().map(|&k| streams[k].port).collect();
    // the placeholders the demux negotiates with, as `ogg_primary_stream` plugs from
    let caps: Vec<Caps> = sel
        .iter()
        .map(|&k| crate::oggdemux::OggDemux::output_caps(streams[k].port.codec))
        .collect();
    Some((Box::new(crate::oggdemux::OggDemuxN::new(ports)), caps))
}

/// `oggdemux` explicit fan-out: build the multi-output demuxer, dropping
/// the per-port caps (each branch names its own decode chain).
#[cfg(feature = "std")]
pub fn ogg_demux_select(
    name: &str,
    location: &str,
    pads: &[PadRequest],
) -> Option<Box<dyn DynMultiOutputElement>> {
    (name == "oggdemux")
        .then(|| ogg_select(location, |kinds| resolve_pads(kinds, pads)).map(|(d, _)| d))
        .flatten()
}

// probe an FLV file and build an `FlvDemuxN` with the requested ports and their caps
#[cfg(feature = "std")]
fn flv_select(
    location: &str,
    select: impl FnOnce(&[PadKind]) -> Option<Vec<usize>>,
) -> Option<(Box<dyn DynMultiOutputElement>, Vec<Caps>)> {
    use crate::flvdemux::{forwardable_ports, FlvDemux, FlvDemuxN, FlvPort};
    let ports = forwardable_ports(&read_prefix(location)?);
    let kinds: Vec<PadKind> = ports
        .iter()
        .map(|port| {
            if FlvDemux::is_video(port.stream) {
                PadKind::Video
            } else {
                PadKind::Audio
            }
        })
        .collect();
    let selected: Vec<_> = select(&kinds)?.into_iter().map(|i| ports[i]).collect();
    if selected.is_empty() {
        return None;
    }
    let caps = selected.iter().map(FlvPort::caps).collect();
    Some((Box::new(FlvDemuxN::new(&selected)), caps))
}

#[cfg(feature = "std")]
pub fn flv_demux_select(
    name: &str,
    location: &str,
    pads: &[PadRequest],
) -> Option<Box<dyn DynMultiOutputElement>> {
    (name == "flvdemux")
        .then(|| flv_select(location, |kinds| resolve_pads(kinds, pads)).map(|(d, _)| d))
        .flatten()
}

#[cfg(feature = "std")]
pub fn flv_decodebin_select(
    location: &str,
    caps: &Caps,
) -> Option<(Box<dyn DynMultiOutputElement>, Vec<UriFanoutPort>)> {
    if !is_container(caps, &[ByteStreamEncoding::Flv]) {
        return None;
    }
    flv_select(location, every_stream).map(|(demux, caps)| (demux, uncropped_ports(caps)))
}

// behind `rtmpsrc` there is no file to probe: each port takes the stream its consumer accepts, an `audio_N` or `video_N` pad track N
#[cfg(feature = "std")]
pub fn flv_demux_caps_select(
    name: &str,
    wanted: &[Option<g2g_core::CapsSet>],
    pads: &[PadRequest],
) -> Option<Box<dyn DynMultiOutputElement>> {
    use crate::flvdemux::{stream_carrying, FlvDemuxN, FlvPort};
    if name != "flvdemux" {
        return None;
    }
    let ports: Option<Vec<FlvPort>> = wanted
        .iter()
        .zip(pads)
        .map(|(accepted, pad)| {
            let track_id = match pad.kind {
                PadKind::Audio | PadKind::Video => u8::try_from(pad.index).ok()?,
                _ => crate::flv::LEGACY_AUDIO_TRACK,
            };
            Some(FlvPort {
                stream: stream_carrying(accepted.as_ref(), pad.kind)?,
                track_id,
                legacy_audio_layout: None,
            })
        })
        .collect();
    let mut demux = FlvDemuxN::new(&ports?);
    for port in (0..wanted.len()).filter(|&port| wanted[port].is_none()) {
        demux = demux.with_any_codec(port);
    }
    Some(Box::new(demux))
}

/// Probe an MPEG-TS file and build a [`TsDemuxN`](crate::tsdemux::TsDemuxN) with
/// the requested streams + their caps. Shared by `tsdemux` demux-select and
/// `decodebin` fan-out. Declines a non-MPEG-TS file.
#[cfg(feature = "std")]
fn ts_select(
    location: &str,
    select: impl FnOnce(&[PadKind]) -> Option<Vec<usize>>,
) -> Option<(Box<dyn DynMultiOutputElement>, Vec<Caps>)> {
    let prefix = read_prefix(location)?;
    let infos = crate::tsdemux::forwardable_streams(&mut ts_demuxer_from_prefix(&prefix));
    if infos.is_empty() {
        return None;
    }
    // MPEG-TS carries no subtitle track in the demuxer, so a `d.text_0` request
    // finds no `Text` kind and declines (M477).
    let kinds: Vec<PadKind> = infos
        .iter()
        .map(|i| {
            if i.video {
                PadKind::Video
            } else {
                PadKind::Audio
            }
        })
        .collect();
    let sel = select(&kinds)?;
    let selected: Vec<_> = sel.iter().map(|&i| infos[i].clone()).collect();
    let caps: Vec<Caps> = selected.iter().map(|info| info.caps.clone()).collect();
    Some((
        Box::new(crate::tsdemux::TsDemuxN::from_stream_infos(&selected)),
        caps,
    ))
}

/// `tsdemux` explicit fan-out.
#[cfg(feature = "std")]
pub fn ts_demux_select(
    name: &str,
    location: &str,
    pads: &[PadRequest],
) -> Option<Box<dyn DynMultiOutputElement>> {
    (name == "tsdemux")
        .then(|| ts_select(location, |kinds| resolve_pads(kinds, pads)).map(|(d, _)| d))
        .flatten()
}

#[cfg(feature = "std")]
pub fn ts_demux_caps_select(
    name: &str,
    wanted: &[Option<g2g_core::CapsSet>],
    pads: &[PadRequest],
) -> Option<Box<dyn DynMultiOutputElement>> {
    if name != "tsdemux" {
        return None;
    }
    let streams: Option<Vec<_>> = wanted
        .iter()
        .zip(pads)
        .map(|(accepted, pad)| crate::tsdemux::stream_carrying(accepted.as_ref(), pad.kind))
        .collect();
    let mut demux = crate::tsdemux::TsDemuxN::new(streams?);
    for (port, pad) in pads.iter().enumerate() {
        let kind = crate::demuxstream::named_stream_type(pad.kind);
        if let (None, Some(kind)) = (&wanted[port], kind) {
            demux = demux.with_nth_of_kind(port, kind, pad.index);
        }
    }
    Some(Box::new(demux))
}

/// `decodebin` fan-out over an MPEG-TS file: the demuxer + per-port caps.
#[cfg(feature = "std")]
pub fn ts_decodebin_select(
    location: &str,
    caps: &Caps,
) -> Option<(Box<dyn DynMultiOutputElement>, Vec<UriFanoutPort>)> {
    if !is_container(caps, &[ByteStreamEncoding::MpegTs]) {
        return None;
    }
    ts_select(location, every_stream).map(|(demux, caps)| (demux, uncropped_ports(caps)))
}

/// Bare-`decodebin` primary-stream hook for MPEG-TS: a `filesrc
/// location=X.ts ! decodebin` needs the single-stream
/// [`TsDemux`](crate::tsdemux::TsDemux) to select the stream the PMT actually
/// carries. Unlike the container demuxers, `TsDemux` cannot derive its output
/// caps from the file (its port is fixed before parsing a byte, defaulting to
/// H.264), so a non-H.264 video stream (MPEG-2, H.265) would negotiate an
/// H.264 decoder and fail. Sniff the PMT; decline (`None`) a non-TS file or an
/// empty PMT, else return `tsdemux` with a `stream=<codec>` selection and the
/// elementary caps for each stream, video first.
#[cfg(feature = "std")]
pub fn ts_primary_stream(location: &str, caps: &Caps) -> Option<ContainerStreams> {
    if !matches!(
        caps,
        Caps::ByteStream {
            encoding: ByteStreamEncoding::MpegTs
        }
    ) {
        return None;
    }
    ts_streams(&read_prefix(location)?)
}

#[cfg(feature = "std")]
fn ts_streams(prefix: &[u8]) -> Option<ContainerStreams> {
    let mut probed = crate::tsdemux::probe_streams(&mut ts_demuxer_from_prefix(prefix));
    if probed.forwardable.is_empty() && probed.unsupported.is_empty() {
        return None;
    }
    // every stream names its codec, the port default is h264 regardless of the PMT
    probed.forwardable.sort_by_key(|i| !i.video);
    let streams = probed
        .forwardable
        .into_iter()
        .map(|info| PrimaryStream {
            demux: "tsdemux",
            props: pinned_stream_selection(
                crate::tsdemux::ts_stream_to_str(info.stream),
                "pid",
                info.pid.into(),
            ),
            caps: info.caps,
            has_clean_aperture: false,
            has_tile_grid: false,
            encrypted: info.encrypted,
        })
        .collect();
    Some(ContainerStreams {
        streams,
        unsupported: probed.unsupported.into_iter().map(String::from).collect(),
    })
}

/// Bare-`decodebin` primary-stream hook for FLV: the FLV sibling of
/// [`ts_primary_stream`]. [`FlvDemux`](crate::flvdemux::FlvDemux) defaults to its
/// H.264 port, so a VP6, Sorenson or audio-only FLV would plug a decoder that
/// never receives a frame. Lists a `flvdemux stream=` selection for each codec
/// the file's tags carry, video first. Declines a non-FLV file and one with no
/// readable tag.
#[cfg(feature = "std")]
pub fn flv_primary_stream(location: &str, caps: &Caps) -> Option<ContainerStreams> {
    if !matches!(
        caps,
        Caps::ByteStream {
            encoding: ByteStreamEncoding::Flv
        }
    ) {
        return None;
    }
    let prefix = read_prefix(location)?;
    let streams: Vec<PrimaryStream> = crate::flvdemux::forwardable_streams(&prefix)
        .into_iter()
        .map(|(stream, caps)| PrimaryStream {
            demux: "flvdemux",
            props: stream_selection(crate::flvdemux::flv_stream_to_str(stream)),
            caps,
            has_clean_aperture: false,
            has_tile_grid: false,
            encrypted: false,
        })
        .collect();
    let unsupported = crate::flv::unsupported_codecs(&prefix);
    if streams.is_empty() && unsupported.is_empty() {
        return None;
    }
    Some(ContainerStreams {
        streams,
        unsupported,
    })
}

/// Bare-`decodebin` primary-stream hook for MP4: the MP4 sibling of
/// [`ts_primary_stream`]. Lists the file's streams as selections on the
/// single-stream [`Mp4Demux`](crate::mp4demux::Mp4Demux): each video track with
/// its codec named (the demux port's nominal default is H.264, so a
/// codec-specific decoder like `rav1ddec` against an AV1 mp4 would otherwise
/// fail startup negotiation), then each audio track by format (`stream=aac`,
/// which an audio-only `.m4a` needs because the default video port would plug
/// a video decoder and fail "no caps overlap"). A codec the demux cannot name
/// is left out. Declines a non-MP4 file or an empty track set.
#[cfg(feature = "std")]
pub fn mp4_primary_stream(location: &str, caps: &Caps) -> Option<ContainerStreams> {
    if !matches!(
        caps,
        Caps::ByteStream {
            encoding: ByteStreamEncoding::Mp4
        }
    ) {
        return None;
    }
    let Some(moov) = read_mp4_top_level_box(location, b"moov") else {
        // HEIF and AVIF keep their pictures as items in a top-level `meta`, with no track
        return read_mp4_top_level_box(location, b"meta")
            .map(|meta| heif_primary_stream(location, &meta));
    };
    movie_streams(location, &moov)
}

// `moov` is any stretch of the file with the whole box in it
#[cfg(feature = "std")]
fn movie_streams(location: &str, moov: &[u8]) -> Option<ContainerStreams> {
    let mut infos = crate::mp4demuxn::forwardable_streams(moov);
    let mut unsupported = crate::mp4demuxn::unsupported_sample_entries(moov);
    if crate::mp4box::find_box(moov, b"moov")
        .and_then(|body| crate::mp4box::find_box(body, b"cmov"))
        .is_some()
    {
        unsupported.push(String::from("compressed movie header (cmov)"));
    }
    if infos.is_empty() && unsupported.is_empty() {
        return None;
    }
    infos.sort_by_key(|i| !i.video);
    let cropped = crate::mp4demuxn::clean_aperture_tracks(moov);
    let encrypted = crate::mp4demuxn::encrypted_tracks(moov);
    let streams = infos
        .into_iter()
        .filter_map(|info| {
            let has_clean_aperture =
                crops_clean_aperture(location, cropped.contains(&info.track_id));
            let stream = match info.caps {
                Caps::CompressedVideo { codec, .. } => {
                    crate::mp4demux::mp4_video_stream_str(codec)?
                }
                Caps::RawVideo { format, .. } => crate::mp4demux::mp4_raw_stream_str(format, None),
                Caps::LosslesslyCompressed {
                    compression,
                    original: Some(ref original),
                } => {
                    let Caps::RawVideo { format, .. } = **original else {
                        return None;
                    };
                    crate::mp4demux::mp4_raw_stream_str(format, Some(compression))
                }
                Caps::Audio { format, .. } => crate::mp4demux::mp4_audio_stream_str(format)?,
                _ => return None,
            };
            Some(PrimaryStream {
                demux: "qtdemux",
                props: pinned_stream_selection(&stream, "track-id", info.track_id.into()),
                caps: info.caps,
                has_clean_aperture,
                has_tile_grid: false,
                encrypted: encrypted.contains(&info.track_id),
            })
        })
        .collect();
    #[cfg(all(
        any(target_os = "linux", target_os = "macos", windows),
        feature = "ffmpeg-long-tail"
    ))]
    let (streams, unsupported) = name_undecodable_tagged(streams, unsupported);
    Some(ContainerStreams {
        streams,
        unsupported,
    })
}

#[cfg(feature = "std")]
fn heif_primary_stream(location: &str, meta: &[u8]) -> ContainerStreams {
    let stream = crate::heif::primary_image(meta).ok().and_then(|image| {
        let caps = crate::mp4demuxn::real_caps(&image.track.kind);
        let Caps::CompressedVideo { codec, .. } = caps else {
            return None;
        };
        Some(PrimaryStream {
            demux: "qtdemux",
            props: pinned_stream_selection(
                &crate::mp4demux::mp4_video_stream_str(codec)?,
                "track-id",
                image.track.track_id.into(),
            ),
            caps,
            has_clean_aperture: crops_clean_aperture(
                location,
                image.track.clean_aperture.is_some(),
            ),
            has_tile_grid: image.is_grid(),
            encrypted: false,
        })
    });
    match stream {
        Some(stream) => ContainerStreams {
            streams: alloc::vec![stream],
            unsupported: Vec::new(),
        },
        None => ContainerStreams {
            streams: Vec::new(),
            unsupported: alloc::vec![String::from("HEIF image items")],
        },
    }
}

/// Bare-`decodebin` primary-stream hook for Matroska: the mkv sibling of
/// [`ts_primary_stream`]. Lists the file's streams as selections by name
/// (`matroskademux stream=<codec>`), video tracks first (the demux port's
/// parameterless default is VP9, so a codec-specific decoder like `rav1ddec`
/// against an AV1 webm would otherwise fail startup negotiation on the nominal
/// caps, and an audio-only `.mka` would fail on the default video port).
/// Declines when the prefix does not parse as Matroska or carries no
/// forwardable track.
pub fn mkv_primary_stream(location: &str, caps: &Caps) -> Option<ContainerStreams> {
    if !matches!(
        caps,
        Caps::ByteStream {
            encoding: ByteStreamEncoding::Matroska
        }
    ) {
        return None;
    }
    let prefix = read_prefix(location)?;
    let mut demux = crate::matroska::MatroskaDemuxer::new();
    demux.push_data(&prefix);
    let mut infos = crate::mkvdemux::forwardable_streams(&demux);
    let encoded = crate::mkvdemux::encoded_streams(&demux);
    infos.retain(|info| !encoded.contains(&info.stream));
    let mut unsupported = demux.unmapped_codec_ids().to_vec();
    unsupported.extend(encoded.into_iter().map(|stream| {
        alloc::format!(
            "{} under a ContentEncoding g2g does not undo (encryption, or bzip2 / lzo without matroska-compression)",
            crate::mkvdemux::mkv_stream_str(stream)
        )
    }));
    if infos.is_empty() && unsupported.is_empty() {
        return None;
    }
    infos.sort_by_key(|i| !i.video);
    let streams = infos
        .into_iter()
        .map(|info| PrimaryStream {
            demux: "matroskademux",
            props: pinned_stream_selection(
                &crate::mkvdemux::mkv_stream_str(info.stream),
                "track-number",
                info.track_number,
            ),
            caps: info.caps,
            has_clean_aperture: false,
            has_tile_grid: false,
            encrypted: false,
        })
        .collect();
    #[cfg(all(
        any(target_os = "linux", target_os = "macos", windows),
        feature = "ffmpeg-long-tail"
    ))]
    let (streams, unsupported) = name_undecodable_tagged(streams, unsupported);
    Some(ContainerStreams {
        streams,
        unsupported,
    })
}

// content whose codec the sniff recognizes but g2g cannot decode, whatever its container caps say
#[cfg(feature = "std")]
pub fn unsupported_codec_primary_stream(location: &str, _caps: &Caps) -> Option<ContainerStreams> {
    let header = read_sniff_window(location)?;
    let codec = crate::typefind::unsupported_codec(&header)?;
    Some(ContainerStreams {
        streams: Vec::new(),
        unsupported: alloc::vec![String::from(codec)],
    })
}

// a WAV file's `fmt ` chunk, so the decode chain plugs from its real format rather than wavparse's placeholder
#[cfg(feature = "std")]
pub fn wav_primary_stream(location: &str, caps: &Caps) -> Option<ContainerStreams> {
    if !matches!(
        caps,
        Caps::ByteStream {
            encoding: ByteStreamEncoding::Wav
        }
    ) {
        return None;
    }
    let prefix = read_prefix(location)?;
    Some(match crate::wavparse::probe_stream(&prefix)? {
        crate::wavparse::WavStream::Readable(caps) => ContainerStreams {
            streams: alloc::vec![PrimaryStream {
                demux: "wavparse",
                props: wav_stream_selection(&caps),
                caps,
                has_clean_aperture: false,
                has_tile_grid: false,
                encrypted: false,
            }],
            unsupported: Vec::new(),
        },
        crate::wavparse::WavStream::UnreadableTag(tag) => ContainerStreams {
            streams: Vec::new(),
            unsupported: alloc::vec![crate::waveformat::format_tag_name(tag)],
        },
    })
}

// a tagged, MP3 or AC-3 WAV stream has wavparse negotiate its output as that codec
#[cfg(feature = "std")]
fn wav_stream_selection(caps: &Caps) -> Vec<(alloc::string::String, alloc::string::String)> {
    match caps {
        Caps::Audio { format, .. } => crate::wavparse::audio_stream_str(*format)
            .map_or_else(Vec::new, |name| stream_selection(&name)),
        _ => Vec::new(),
    }
}

pub fn ivf_primary_stream(location: &str, caps: &Caps) -> Option<ContainerStreams> {
    if !matches!(
        caps,
        Caps::ByteStream {
            encoding: ByteStreamEncoding::Ivf
        }
    ) {
        return None;
    }
    let prefix = read_prefix(location)?;
    let stream = PrimaryStream {
        demux: "ivfdemux",
        props: stream_selection(crate::ivfdemux::IvfDemux::stream_name(&prefix)?),
        caps: crate::ivfdemux::IvfDemux::stream_caps(&prefix)?,
        has_clean_aperture: false,
        has_tile_grid: false,
        encrypted: false,
    };
    Some(ContainerStreams {
        streams: alloc::vec![stream],
        unsupported: Vec::new(),
    })
}

/// The `playbin uri=X` hook for a lone-audio-stream file: an elementary
/// audio file (`.flac`) or an Ogg logical stream, which the container hooks
/// decline and the single-stream `file://` fallback (a self-demuxing MP4 video
/// source) cannot play. Probes the content: an Ogg stream builds `FileSrc ->
/// OggDemux(stream=<codec>) -> {decode branch}`; an elementary-audio-typed file
/// wires the decode branch straight off the file source (the parser provider
/// splices `flacparse`). Declines non-`file://` URIs and everything else.
#[cfg(feature = "std")]
pub fn audio_playbin(
    reg: &Registry,
    sinks: &PlaybinSinks<'_>,
    uri: &str,
) -> Result<Option<Graph<GraphNode>>, ParseError> {
    let Some((path, prefix)) = open_file_prefix(uri) else {
        return Ok(None);
    };
    let mut graph: Graph<GraphNode> = Graph::new();
    if prefix.starts_with(b"OggS") {
        let mut demux = crate::ogg::OggDemuxer::new();
        demux.push_data(&prefix);
        let Some(first) = forwardable_ogg_streams(&demux)
            .into_iter()
            .find(|s| !s.is_video())
        else {
            return Ok(None);
        };
        let Some(stream) = ogg_mapping(first.port.codec) else {
            return Ok(None);
        };
        let source = crate::filesrc::FileSrc::new(
            &path,
            Caps::ByteStream {
                encoding: ByteStreamEncoding::Ogg,
            },
        );
        let src = graph.add_source(GraphNodeRef::Source(Box::new(source)));
        use g2g_core::AsyncElement as _;
        let mut ogg = crate::oggdemux::OggDemux::new();
        ogg.set_property("stream", g2g_core::PropValue::Str(stream.into()))
            .expect("oggdemux stream property");
        let demux = graph.add_transform(GraphNodeRef::element(ogg));
        graph.link(src, demux).map_err(ParseError::Graph)?;
        let caps = crate::oggdemux::OggDemux::output_caps(first.port.codec);
        wire_audio_branch(reg, sinks, &mut graph, demux, &caps)?;
        return Ok(Some(graph));
    }
    // An elementary audio type by content (`fLaC`, M774): decode off the source.
    let caps = match read_sniff_window(&path)
        .as_deref()
        .and_then(crate::typefind::sniff_caps)
    {
        Some(caps @ Caps::Audio { .. }) => caps,
        _ => return Ok(None),
    };
    let source = crate::filesrc::FileSrc::new(&path, caps.clone());
    let src = graph.add_source(GraphNodeRef::Source(Box::new(source)));
    wire_audio_branch(reg, sinks, &mut graph, src, &caps)?;
    Ok(Some(graph))
}

/// Bare-`decodebin` primary-stream hook for Ogg: the Ogg sibling of
/// [`ts_primary_stream`]. [`OggDemux`](crate::oggdemux::OggDemux) defaults to its
/// Opus port, so `filesrc location=X.oga ! decodebin` on an Ogg-FLAC / Vorbis
/// file would plug an Opus decoder. Lists an `oggdemux stream=` selection for
/// each logical bitstream g2g reads, video first. Declines a non-Ogg file and
/// one with no readable bitstream.
#[cfg(feature = "std")]
pub fn ogg_primary_stream(location: &str, caps: &Caps) -> Option<ContainerStreams> {
    if !matches!(
        caps,
        Caps::ByteStream {
            encoding: ByteStreamEncoding::Ogg
        }
    ) {
        return None;
    }
    let prefix = read_prefix(location)?;
    let mut demux = crate::ogg::OggDemuxer::new();
    demux.push_data(&prefix);
    let mut forwardable = forwardable_ogg_streams(&demux);
    forwardable.sort_by_key(|ogg| !ogg.is_video());
    let streams: Vec<PrimaryStream> = forwardable
        .into_iter()
        .filter_map(|ogg| {
            Some(PrimaryStream {
                demux: "oggdemux",
                props: stream_selection(ogg_mapping(ogg.port.codec)?),
                // The placeholder the demux declares for the decoder search (it
                // refines the concrete header values via CapsChanged at runtime).
                caps: crate::oggdemux::OggDemux::output_caps(ogg.port.codec),
                has_clean_aperture: false,
                has_tile_grid: false,
                encrypted: false,
            })
        })
        .collect();
    if streams.is_empty() {
        return None;
    }
    Some(ContainerStreams {
        streams,
        unsupported: Vec::new(),
    })
}

/// Probe an MP4 file and build an [`Mp4DemuxN`](crate::mp4demuxn::Mp4DemuxN) with
/// the requested tracks + their caps. Shared by `qtdemux` demux-select and
/// `decodebin` fan-out. Declines a non-MP4 file.
#[cfg(feature = "std")]
fn mp4_select(
    location: &str,
    select: impl FnOnce(&[PadKind]) -> Option<Vec<usize>>,
) -> Option<(Box<dyn DynMultiOutputElement>, Vec<UriFanoutPort>)> {
    let moov = read_mp4_top_level_box(location, b"moov")?;
    // Selection order: A/V tracks first, then subtitle (`tx3g`/`wvtt`/`stpp`)
    // tracks (M477), so a `d.text_0` request maps to the container's text track.
    // `Mp4DemuxN` forwards a `tx3g`/`wvtt` cue as `Text{Utf8}` (a `stpp` track as
    // `Text{Ttml}`, which a following `subparse` reduces to `Text{Utf8}`).
    let mut infos = crate::mp4demuxn::forwardable_streams(&moov);
    let mut kinds: Vec<PadKind> = infos
        .iter()
        .map(|i| {
            if i.video {
                PadKind::Video
            } else {
                PadKind::Audio
            }
        })
        .collect();
    for text in crate::mp4demuxn::subtitle_streams(&moov) {
        kinds.push(PadKind::Text);
        infos.push(text);
    }
    if infos.is_empty() {
        return None;
    }
    let sel = select(&kinds)?;
    let selected: Vec<_> = sel.iter().map(|&i| infos[i].clone()).collect();
    let ports: Vec<_> = selected
        .iter()
        .map(|info| crate::mp4demuxn::Mp4Port {
            track_id: info.track_id,
            caps: info.caps.clone(),
        })
        .collect();
    Some((
        Box::new(crate::mp4demuxn::Mp4DemuxN::new(ports)),
        mp4_ports(location, &moov, &selected),
    ))
}

/// `qtdemux` explicit fan-out.
#[cfg(feature = "std")]
pub fn mp4_demux_select(
    name: &str,
    location: &str,
    pads: &[PadRequest],
) -> Option<Box<dyn DynMultiOutputElement>> {
    (name == "qtdemux")
        .then(|| mp4_select(location, |kinds| resolve_pads(kinds, pads)).map(|(d, _)| d))
        .flatten()
}

#[cfg(feature = "std")]
pub fn mp4_demux_caps_select(
    name: &str,
    wanted: &[Option<g2g_core::CapsSet>],
    pads: &[PadRequest],
) -> Option<Box<dyn DynMultiOutputElement>> {
    if name != "qtdemux" {
        return None;
    }
    let demux = crate::mp4demuxn::Mp4DemuxN::for_pads(wanted, pads)?;
    Some(Box::new(demux))
}

/// `decodebin` fan-out over an MP4 file: the demuxer + per-port caps.
#[cfg(feature = "std")]
pub fn mp4_decodebin_select(
    location: &str,
    caps: &Caps,
) -> Option<(Box<dyn DynMultiOutputElement>, Vec<UriFanoutPort>)> {
    if !is_container(
        caps,
        &[ByteStreamEncoding::Mp4, ByteStreamEncoding::IsoBmff],
    ) {
        return None;
    }
    mp4_select(location, every_stream)
}

/// Probe an AVI file and build an [`AviDemuxN`](crate::avidemux::AviDemuxN) with
/// one port per pad request. Shared by `avidemux` demux-select and
/// `decodebin` fan-out. Declines a non-AVI file or an unsatisfiable request.
#[cfg(feature = "std")]
fn avi_select(
    location: &str,
    select: impl FnOnce(&[PadKind]) -> Option<Vec<usize>>,
) -> Option<(Box<dyn DynMultiOutputElement>, Vec<Caps>)> {
    let prefix = read_prefix(location)?;
    let infos = crate::avidemux::forwardable_streams(&prefix);
    if infos.is_empty() {
        return None;
    }
    let kinds: Vec<PadKind> = infos
        .iter()
        .map(|i| {
            if i.video {
                PadKind::Video
            } else {
                PadKind::Audio
            }
        })
        .collect();
    let sel = select(&kinds)?;
    let ports: Vec<_> = sel.iter().map(|&i| infos[i].clone()).collect();
    let caps: Vec<Caps> = ports.iter().map(|p| p.caps.clone()).collect();
    Some((Box::new(crate::avidemux::AviDemuxN::new(ports)), caps))
}

/// `avidemux` explicit fan-out.
#[cfg(feature = "std")]
pub fn avi_demux_select(
    name: &str,
    location: &str,
    pads: &[PadRequest],
) -> Option<Box<dyn DynMultiOutputElement>> {
    (name == "avidemux")
        .then(|| avi_select(location, |kinds| resolve_pads(kinds, pads)).map(|(d, _)| d))
        .flatten()
}

/// `decodebin` fan-out over an AVI file: the demuxer + per-port caps.
#[cfg(feature = "std")]
pub fn avi_decodebin_select(
    location: &str,
    caps: &Caps,
) -> Option<(Box<dyn DynMultiOutputElement>, Vec<UriFanoutPort>)> {
    if !is_container(caps, &[ByteStreamEncoding::Avi]) {
        return None;
    }
    avi_select(location, every_stream).map(|(demux, caps)| (demux, uncropped_ports(caps)))
}

/// Bare-`decodebin` primary-stream hook for AVI:
/// [`AviDemux`](crate::avidemux::AviDemux) defaults to the file's video stream,
/// so an audio-only AVI, or one whose codec is not the nominal H.264, needs the
/// `stream=` selection naming what the file actually carries. Lists each
/// stream with a `stream=` name, video first. Declines a non-AVI file.
#[cfg(feature = "std")]
pub fn avi_primary_stream(location: &str, caps: &Caps) -> Option<ContainerStreams> {
    if !matches!(
        caps,
        Caps::ByteStream {
            encoding: ByteStreamEncoding::Avi
        }
    ) {
        return None;
    }
    let prefix = read_prefix(location)?;
    let mut infos = crate::avidemux::forwardable_streams(&prefix);
    let unsupported = crate::avidemux::unsupported_codecs(&prefix);
    if infos.is_empty() && unsupported.is_empty() {
        return None;
    }
    infos.sort_by_key(|i| !i.video);
    let streams = infos
        .into_iter()
        .filter_map(|info| {
            let stream = match &info.caps {
                Caps::CompressedVideo { codec, .. } => crate::avidemux::video_stream_str(*codec)?,
                Caps::RawVideo { format, .. } => {
                    String::from(crate::uncompressedvideo::raw_video_stream_str(*format)?)
                }
                Caps::Audio { format, .. } => crate::avidemux::audio_stream_str(*format)?,
                _ => return None,
            };
            Some(PrimaryStream {
                demux: "avidemux",
                props: stream_selection(&stream),
                caps: info.caps,
                has_clean_aperture: false,
                has_tile_grid: false,
                encrypted: false,
            })
        })
        .collect();
    #[cfg(all(
        any(target_os = "linux", target_os = "macos", windows),
        feature = "ffmpeg-long-tail"
    ))]
    let (streams, unsupported) = name_undecodable_tagged(streams, unsupported);
    Some(ContainerStreams {
        streams,
        unsupported,
    })
}

// a tagged stream no decoder takes is named the way its demuxer named it before it forwarded tags
#[cfg(all(
    any(target_os = "linux", target_os = "macos", windows),
    feature = "ffmpeg-long-tail"
))]
fn name_undecodable_tagged(
    streams: Vec<PrimaryStream>,
    mut unsupported: Vec<String>,
) -> (Vec<PrimaryStream>, Vec<String>) {
    let (undecodable, streams): (Vec<_>, Vec<_>) = streams.into_iter().partition(|stream| {
        crate::codectag::tagged_codec_name(&stream.caps).is_some()
            && !crate::ffmpegtagged::decodes(&stream.caps)
    });
    unsupported.extend(
        undecodable
            .iter()
            .filter_map(|stream| crate::codectag::tagged_codec_name(&stream.caps)),
    );
    (streams, unsupported)
}

/// Fetch a text resource synchronously on a throwaway current-thread runtime, for
/// the `playbin uri=hls://...` probe. Returns `None` on any failure, so the
/// hook declines to the single-stream `hls` handler. Network-coupled: validated
/// against a live server, not in CI (like the RTSP / WHIP paths).
#[cfg(feature = "hls")]
fn blocking_get_text(url: &str) -> Option<alloc::string::String> {
    block_on_own_thread(|| async {
        let client = reqwest::Client::new();
        crate::fetch::get_text(&client, url, crate::fetch::MAX_MANIFEST_BYTES).await
    })
    .ok()?
    .ok()
}

// parse-time hooks can run inside the caller's runtime, where block_on panics
#[cfg(any(feature = "rtsp", feature = "hls", feature = "dash"))]
pub(crate) fn block_on_own_thread<F: core::future::Future>(
    make_future: impl FnOnce() -> F + Send,
) -> std::io::Result<F::Output>
where
    F::Output: Send,
{
    std::thread::scope(|scope| {
        scope
            .spawn(|| {
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()?;
                Ok(runtime.block_on(make_future()))
            })
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
    })
}

/// The MPEG-TS elementary-stream selector for an HLS discovered stream, or `None`
/// for a codec `TsDemuxN` cannot route (only H.264 / H.265 video + AAC audio).
#[cfg(feature = "hls")]
fn hls_ts_stream(info: &crate::hlssrc::HlsStreamInfo) -> Option<crate::tsdemux::TsStream> {
    use crate::tsdemux::TsStream;
    match &info.caps {
        Caps::CompressedVideo {
            codec: g2g_core::VideoCodec::H264,
            ..
        } => Some(TsStream::H264),
        Caps::CompressedVideo {
            codec: g2g_core::VideoCodec::H265,
            ..
        } => Some(TsStream::H265),
        Caps::Audio {
            format: AudioFormat::Aac,
            ..
        } => Some(TsStream::Aac),
        _ => None,
    }
}

/// Assemble the `HlsSrc -> TsDemuxN -> {decode -> auto sink}` fan-out from the
/// streams a variant's first MPEG-TS segment carries. The network-free
/// core of [`hls_playbin`], so it is unit-testable: the segment's PMT gives one
/// port per forwardable stream, each pinned to its PID so two tracks of one
/// codec reach their own ports. Returns `Ok(None)` (decline, the single-stream
/// handler takes over) when fewer than two forwardable streams are muxed in.
#[cfg(feature = "hls")]
pub fn build_hls_ts_fanout(
    reg: &Registry,
    sinks: &PlaybinSinks<'_>,
    source_url: &str,
    first_segment: &[u8],
) -> Result<Option<Graph<GraphNode>>, ParseError> {
    let infos = crate::tsdemux::forwardable_streams(&mut ts_demuxer_from_prefix(first_segment));
    if infos.len() < 2 {
        return Ok(None); // not a multi-stream muxed TS variant
    }
    let ports: Vec<UriFanoutPort> = infos
        .iter()
        .map(|info| uncropped_port(info.caps.clone(), info.video))
        .collect();
    build_av_fanout(
        reg,
        sinks,
        Box::new(crate::hlssrc::HlsSrc::new(source_url)),
        Box::new(crate::tsdemux::TsDemuxN::from_stream_infos(&infos)),
        &ports,
    )
    .map(Some)
}

/// Assemble the `HlsSrc -> Mp4DemuxN -> {decode -> auto sink}` fan-out for an
/// fMP4 / CMAF HLS variant, discovering its tracks from the `#EXT-X-MAP`
/// init segment's `moov` ([`crate::mp4demuxn::forwardable_streams`]). The network-free
/// core of the fMP4 branch of [`hls_playbin`], unit-testable on an init segment.
/// `Ok(None)` (decline) when the init carries no forwardable track.
///
/// Note: `Mp4DemuxN` buffers the whole byte stream and parses on EOS, so this
/// fans out a VOD playlist after it ends rather than progressively, the batch
/// limitation of the file-shaped demuxer applied to the segment stream.
#[cfg(feature = "hls")]
pub fn build_hls_fmp4_fanout(
    reg: &Registry,
    sinks: &PlaybinSinks<'_>,
    source_url: &str,
    init: &[u8],
) -> Result<Option<Graph<GraphNode>>, ParseError> {
    let infos = crate::mp4demuxn::forwardable_streams(init);
    if infos.is_empty() {
        return Ok(None); // init segment carries no A/V track
    }
    let av = mp4_ports(source_url, init, &infos);
    let demux_ports: Vec<_> = infos
        .iter()
        .map(|i| crate::mp4demuxn::Mp4Port {
            track_id: i.track_id,
            caps: i.caps.clone(),
        })
        .collect();
    let source = crate::hlssrc::HlsSrc::new(source_url);
    build_av_fanout(
        reg,
        sinks,
        Box::new(source),
        Box::new(crate::mp4demuxn::Mp4DemuxN::new(demux_ports)),
        &av,
    )
    .map(Some)
}

// one graph with a source and a demuxer for each fan-out, None without any
#[cfg(any(feature = "hls", feature = "dash"))]
fn merge_av_fanouts(
    reg: &Registry,
    sinks: &PlaybinSinks<'_>,
    fanouts: impl IntoIterator<Item = UriFanout>,
) -> Result<Option<Graph<GraphNode>>, ParseError> {
    let mut merged: Option<Graph<GraphNode>> = None;
    for UriFanout { head, ports, .. } in fanouts {
        let UriFanoutHead::Demux { source, demux, .. } = head else {
            continue;
        };
        let graph = build_av_fanout(reg, sinks, source, demux, &ports)?;
        match &mut merged {
            Some(merged) => {
                merged.merge(graph);
            }
            None => merged = Some(graph),
        }
    }
    Ok(merged)
}

/// The `playbin uri=X` auto-fan-out hook for HLS (TS and fMP4): probe a
/// `hls://` master playlist, discover its selected variant's renditions, and
/// assemble `HlsSrc -> {TsDemuxN | Mp4DemuxN} -> {decode -> auto sink}`, one branch
/// per elementary stream, the HLS sibling of [`mkv_playbin`] / [`ts_playbin`] /
/// [`mp4_playbin`]. The variant's media playlist picks the demuxer: an
/// `#EXT-X-MAP` init segment is fMP4 (Mp4DemuxN, tracks from the init's moov),
/// otherwise muxed MPEG-TS (TsDemuxN, ports from the first segment's PMT). The
/// `hls` scheme maps to an `https` origin, and an `http(s)` or `file` URL naming an
/// `.m3u8` is fetched as is.
///
/// Declines (`Ok(None)`, so the single-stream [`hls_handler`] takes over) for a
/// URI that names no HLS playlist, a master-probe network failure, a media-only playlist, or a TS
/// variant whose first segment does not fetch or carries fewer than two forwardable
/// streams. Network-coupled: the probe
/// is validated against a live server, not in CI.
/// Assemble the HLS subtitle-overlay graph: the video (and any muxed audio)
/// rides the variant's own MPEG-TS segments through a `TsDemuxN`, the video branch
/// feeding a [`TextOverlayN`](crate::textoverlay::TextOverlayN); the subtitle is a
/// *separate* `#EXT-X-MEDIA:TYPE=SUBTITLES` WebVTT rendition, its own
/// `HlsSrc(text) -> SubParse` source chain in the same graph, linked into the
/// overlay's text pad (the cross-source join, vs the single-demuxer MP4 / MKV
/// overlay). `streams` carries the variant's muxed streams (video required);
/// `subtitle_url` is the resolved rendition playlist. `Ok(None)` (decline) when
/// there is no routable muxed video. The rendition's segments may be raw `.vtt`
/// or fMP4 (`wvtt`): the source de-frames either into the same WebVTT stream, so
/// the graph is the same shape for both.
#[cfg(feature = "hls")]
pub fn build_hls_subtitle_overlay(
    reg: &Registry,
    sinks: &PlaybinSinks<'_>,
    master_url: &str,
    streams: &[crate::hlssrc::HlsStreamInfo],
    subtitle_url: &str,
) -> Result<Option<Graph<GraphNode>>, ParseError> {
    use crate::tsdemux::TsDemuxN;

    // The variant's muxed A/V streams (video + any muxed audio), in order.
    let mut ts_streams = Vec::new();
    let mut av: Vec<UriFanoutPort> = Vec::new();
    for s in streams.iter().filter(|s| s.uri.is_none()) {
        if let Some(ts) = hls_ts_stream(s) {
            ts_streams.push(ts);
            av.push(uncropped_port(s.caps.clone(), s.video));
        }
    }
    let Some(video_idx) = av.iter().position(|p| p.stream_type == StreamType::Video) else {
        return Ok(None); // no routable muxed video to overlay onto
    };
    let outputs = ts_streams.len() as u8;

    let mut graph: Graph<GraphNode> = Graph::new();
    let src = graph.add_source(GraphNodeRef::source(crate::hlssrc::HlsSrc::new(master_url)));
    let demux = graph.add_demux(GraphNodeRef::demux(TsDemuxN::new(ts_streams)), outputs);
    graph.link(src, demux.input()).map_err(ParseError::Graph)?;

    let overlay = wire_overlay_av(
        reg,
        sinks,
        &mut graph,
        demux,
        &av,
        video_idx,
        GraphNodeRef::muxer(crate::textoverlay::TextOverlayN::new()),
    )?;

    // The subtitle rendition is a separate source: its WebVTT text flows through
    // SubParse into the overlay's text pad.
    let sub_src = graph.add_source(GraphNodeRef::source(
        crate::hlssrc::HlsSrc::new(subtitle_url).with_text(),
    ));
    link_text_into_overlay(
        &mut graph,
        overlay,
        sub_src.into(),
        &Caps::Text {
            format: g2g_core::TextFormat::WebVtt,
        },
    )?;
    Ok(Some(graph))
}

/// Assemble the *three-source* HLS subtitle-overlay graph: a variant that
/// carries video in its own TS segments but pairs it with BOTH a separate audio
/// rendition and a SUBTITLES rendition. The video rides the variant's (video-only)
/// MPEG-TS segments through a `TsDemuxN` into a
/// [`TextOverlayN`](crate::textoverlay::TextOverlayN); the audio is a distinct
/// `#EXT-X-MEDIA` rendition (`HlsSrc -> TsDemuxN -> decode -> auto audio sink`); the
/// subtitle is another distinct WebVTT rendition (`HlsSrc(text) -> SubParse ->
/// overlay text pad`). Three independent sources in one graph, the union of
/// the separate audio fan-out and [`build_hls_subtitle_overlay`]
/// (cross-source text join). `streams` supplies the muxed video stream; `audio_url`
/// / `subtitle_url` are the resolved rendition playlists. `Ok(None)` (decline) when
/// there is no routable muxed video to overlay onto.
#[cfg(feature = "hls")]
pub fn build_hls_separate_subtitle_overlay(
    reg: &Registry,
    sinks: &PlaybinSinks<'_>,
    master_url: &str,
    streams: &[crate::hlssrc::HlsStreamInfo],
    audio_url: &str,
    subtitle_url: &str,
) -> Result<Option<Graph<GraphNode>>, ParseError> {
    use crate::tsdemux::{TsDemuxN, TsStream};

    // The variant's own (video-only) TS stream feeds the overlay's video pad.
    let Some(video) = streams.iter().find(|s| s.video && s.uri.is_none()) else {
        return Ok(None); // no routable muxed video to overlay onto
    };
    let Some(vts) = hls_ts_stream(video) else {
        return Ok(None);
    };

    let clock = crate::hlssrc::SharedPlaylistClock::default();
    let mut graph: Graph<GraphNode> = Graph::new();
    let src = graph.add_source(GraphNodeRef::source(
        crate::hlssrc::HlsSrc::new(master_url).with_shared_clock(clock.clone()),
    ));
    let demux = graph.add_demux(GraphNodeRef::demux(TsDemuxN::new(Vec::from([vts]))), 1);
    graph.link(src, demux.input()).map_err(ParseError::Graph)?;

    // A video-only variant: one A/V entry, the video, at index 0.
    let av = [uncropped_port(video.caps.clone(), true)];
    let overlay = wire_overlay_av(
        reg,
        sinks,
        &mut graph,
        demux,
        &av,
        0,
        GraphNodeRef::muxer(crate::textoverlay::TextOverlayN::new()),
    )?;

    // The separate audio rendition: its own source -> demux -> decode -> auto sink.
    let audio_src = graph.add_source(GraphNodeRef::source(
        crate::hlssrc::HlsSrc::new(audio_url).with_shared_clock(clock),
    ));
    let audio_demux = graph.add_demux(
        GraphNodeRef::demux(TsDemuxN::new(Vec::from([TsStream::Aac]))),
        1,
    );
    graph
        .link(audio_src, audio_demux.input())
        .map_err(ParseError::Graph)?;
    let asink = reg
        .make_element(sinks.audio)
        .ok_or_else(|| ParseError::UnknownElement(sinks.audio.to_string()))?;
    let asnk = graph.add_sink(GraphNodeRef::Element(asink));
    let audio_caps = Caps::Audio {
        format: AudioFormat::Aac,
        channels: 0,
        sample_rate: 0,
        channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
    };
    reg.decodebin(
        &mut graph,
        audio_demux.out(0),
        asnk,
        &audio_caps,
        &is_raw_audio,
        PLAYBIN_MAX_DEPTH,
    )
    .map_err(|e| map_decode_err(&audio_caps, e))?;

    // The separate subtitle rendition: WebVTT text -> SubParse -> overlay text pad.
    let sub_src = graph.add_source(GraphNodeRef::source(
        crate::hlssrc::HlsSrc::new(subtitle_url).with_text(),
    ));
    link_text_into_overlay(
        &mut graph,
        overlay,
        sub_src.into(),
        &Caps::Text {
            format: g2g_core::TextFormat::WebVtt,
        },
    )?;
    Ok(Some(graph))
}

/// Assemble the muxed-TS HLS closed-caption overlay: the CEA-608 / 708
/// sibling of [`build_hls_ts_fanout`]. The variant's muxed MPEG-TS streams fan out
/// through a `TsDemuxN`, the video port teed so one copy decodes for display and the
/// other feeds a [`CcExtract`](crate::ccextract::CcExtract) into a `TextOverlayN`, so
/// the in-SEI CEA-608 / 708 captions render on screen, the HLS analog of
/// [`ts_playbin`]'s `#closed-captions=`. Any muxed audio fans out to its own sink.
/// `Ok(None)` (decline) when no routable muxed video carries the captions.
#[cfg(feature = "hls")]
pub fn build_hls_ts_cc_overlay(
    reg: &Registry,
    sinks: &PlaybinSinks<'_>,
    source_url: &str,
    streams: &[crate::hlssrc::HlsStreamInfo],
    cc: crate::ccextract::CcSource,
) -> Result<Option<Graph<GraphNode>>, ParseError> {
    let mut ts_streams = Vec::new();
    let mut av: Vec<UriFanoutPort> = Vec::new();
    for s in streams.iter().filter(|s| s.uri.is_none()) {
        if let Some(ts) = hls_ts_stream(s) {
            ts_streams.push(ts);
            av.push(uncropped_port(s.caps.clone(), s.video));
        }
    }
    let Some(video_idx) = av.iter().position(|p| p.stream_type == StreamType::Video) else {
        return Ok(None); // no routable muxed video to caption
    };
    let source = crate::hlssrc::HlsSrc::new(source_url);
    build_cc_overlay(
        reg,
        sinks,
        Box::new(source),
        Box::new(crate::tsdemux::TsDemuxN::new(ts_streams)),
        &av,
        video_idx,
        cc,
    )
    .map(Some)
}

/// Assemble the fMP4 / CMAF HLS closed-caption overlay: the CEA-608 / 708
/// sibling of [`build_hls_fmp4_fanout`], tracks discovered from the `#EXT-X-MAP`
/// init segment's `moov`. The video track is teed for a display decode and a
/// `CcExtract` caption branch into a `TextOverlayN`; any audio track fans out to its
/// own sink. `Ok(None)` (decline) when the init carries no video track.
#[cfg(feature = "hls")]
pub fn build_hls_fmp4_cc_overlay(
    reg: &Registry,
    sinks: &PlaybinSinks<'_>,
    source_url: &str,
    init: &[u8],
    cc: crate::ccextract::CcSource,
) -> Result<Option<Graph<GraphNode>>, ParseError> {
    let infos = crate::mp4demuxn::forwardable_streams(init);
    let av = mp4_ports(source_url, init, &infos);
    let Some(video_idx) = av.iter().position(|p| p.stream_type == StreamType::Video) else {
        return Ok(None); // init segment carries no video track to caption
    };
    let demux_ports: Vec<_> = infos
        .iter()
        .map(|i| crate::mp4demuxn::Mp4Port {
            track_id: i.track_id,
            caps: i.caps.clone(),
        })
        .collect();
    let source = crate::hlssrc::HlsSrc::new(source_url);
    build_cc_overlay(
        reg,
        sinks,
        Box::new(source),
        Box::new(crate::mp4demuxn::Mp4DemuxN::new(demux_ports)),
        &av,
        video_idx,
        cc,
    )
    .map(Some)
}

/// Assemble the *multi-source* HLS closed-caption overlay for a variant whose
/// video rides its own TS segments while the audio is a separate `#EXT-X-MEDIA`
/// rendition: the video-only TS feeds the caption overlay (tee -> {decode for
/// display, `CcExtract` for the text pad} -> `TextOverlayN`) and the audio rendition
/// is its own `HlsSrc -> TsDemuxN -> decode -> auto sink` chain merged in, the
/// caption analog of the separate audio fan-out. `Ok(None)` (decline) when there
/// is no routable muxed video.
#[cfg(feature = "hls")]
pub fn build_hls_separate_cc_overlay(
    reg: &Registry,
    sinks: &PlaybinSinks<'_>,
    master_url: &str,
    streams: &[crate::hlssrc::HlsStreamInfo],
    audio_url: &str,
    cc: crate::ccextract::CcSource,
) -> Result<Option<Graph<GraphNode>>, ParseError> {
    use crate::tsdemux::{TsDemuxN, TsStream};

    // The variant's own (video-only) TS stream feeds the caption overlay.
    let Some(video) = streams.iter().find(|s| s.video && s.uri.is_none()) else {
        return Ok(None); // no routable muxed video to caption
    };
    let Some(vts) = hls_ts_stream(video) else {
        return Ok(None);
    };

    let clock = crate::hlssrc::SharedPlaylistClock::default();
    let mut graph: Graph<GraphNode> = Graph::new();
    let src = graph.add_source(GraphNodeRef::source(
        crate::hlssrc::HlsSrc::new(master_url).with_shared_clock(clock.clone()),
    ));
    let demux = graph.add_demux(GraphNodeRef::demux(TsDemuxN::new(Vec::from([vts]))), 1);
    graph.link(src, demux.input()).map_err(ParseError::Graph)?;
    let av = [uncropped_port(video.caps.clone(), true)];
    wire_cc_overlay(reg, sinks, &mut graph, demux, &av, 0, cc)?;

    // The separate audio rendition: its own source -> demux -> audio branch, merged.
    let audio_caps = Caps::Audio {
        format: AudioFormat::Aac,
        channels: 0,
        sample_rate: 0,
        channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
    };
    let audio_graph = build_av_fanout(
        reg,
        sinks,
        Box::new(crate::hlssrc::HlsSrc::new(audio_url).with_shared_clock(clock)),
        Box::new(TsDemuxN::new(Vec::from([TsStream::Aac]))),
        &[uncropped_port(audio_caps, false)],
    )?;
    graph.merge(audio_graph);
    Ok(Some(graph))
}

/// Resolve the playlist URL of the chosen `#EXT-X-MEDIA` rendition in `group`
/// (language pick: `language` -> DEFAULT -> first), absolute against
/// `base_url`. `None` when there is no group, no matching rendition, or the chosen
/// rendition has no `URI` (a track muxed into the variant rather than its own
/// playlist).
#[cfg(feature = "hls")]
fn resolve_rendition(
    master: &crate::hls::MasterPlaylist,
    base_url: &str,
    group: Option<&str>,
    media_type: crate::hls::MediaType,
    language: Option<&str>,
) -> Option<alloc::string::String> {
    let r = master.pick_rendition(media_type, group?, language)?;
    Some(crate::fetch::resolve_url(base_url, r.uri.as_ref()?))
}

// the streams a playlist or MPD URI asks for in its fragment, which is never sent to the server
#[cfg(any(feature = "hls", feature = "dash"))]
#[derive(Debug, Default)]
pub(crate) struct StreamHints {
    pub(crate) audio_language: Option<String>,
    #[cfg(feature = "hls")]
    subtitle_language: Option<String>,
    #[cfg(feature = "hls")]
    closed_captions: Option<crate::ccextract::CcSource>,
}

// `uri` without its fragment, and the hints of `#audio-lang=fr&subtitle-lang=en`
#[cfg(any(feature = "hls", feature = "dash"))]
pub(crate) fn stream_hints(uri: &str) -> (&str, StreamHints) {
    let (url, fragment) = uri.split_once('#').unwrap_or((uri, ""));
    let mut hints = StreamHints::default();
    for (key, value) in fragment.split('&').filter_map(|hint| hint.split_once('=')) {
        match key {
            "audio-lang" => hints.audio_language = Some(value.to_string()),
            #[cfg(feature = "hls")]
            "subtitle-lang" | "text-lang" => hints.subtitle_language = Some(value.to_string()),
            // captions ride the video's SEI, so no playlist lists them
            #[cfg(feature = "hls")]
            "closed-captions" | "cc" => hints.closed_captions = parse_cc_source(value),
            _ => {}
        }
    }
    (url, hints)
}

/// An `hls://` URI's playlists, fetched and parsed: the origin URL every branch
/// reads, the master, the variant chosen from it, and that variant's media
/// playlist (whose `#EXT-X-MAP` says the packaging). Shared by [`hls_playbin`]
/// and [`hls_uri_fanout`], which differ only in what they build over it.
#[cfg(feature = "hls")]
struct HlsPlaylists {
    source_url: alloc::string::String,
    master: crate::hls::MasterPlaylist,
    variant: crate::hls::Variant,
    media: HlsMedia,
}

#[cfg(feature = "hls")]
struct HlsMedia {
    url: String,
    playlist: crate::hls::MediaPlaylist,
}

#[cfg(feature = "hls")]
impl HlsMedia {
    fn fetch(url: String) -> Option<Self> {
        let text = blocking_get_text(&url)?;
        let Ok(crate::hls::Playlist::Media(playlist)) = crate::hls::parse(&text) else {
            return None; // a master pointing at a master, or a parse error
        };
        Some(Self { url, playlist })
    }

    fn first_media(&self) -> Option<crate::hlssrc::FirstMedia> {
        block_on_own_thread(|| async {
            let client = reqwest::Client::new();
            crate::hlssrc::first_media(&client, &self.url, &self.playlist).await
        })
        .ok()?
        .ok()
    }
}

/// Fetch and parse the master at `source_url` plus its chosen variant's media
/// playlist. `None` (so the caller declines to the single-stream handler) on a
/// failed fetch or parse, a URI naming a media playlist rather than a master, or
/// a master offering no variant. Two blocking fetches: network-coupled,
/// validated against a live server rather than in CI.
#[cfg(feature = "hls")]
fn hls_playlists(source_url: alloc::string::String) -> Option<HlsPlaylists> {
    let master_text = blocking_get_text(&source_url)?;
    let Ok(crate::hls::Playlist::Master(master)) = crate::hls::parse(&master_text) else {
        return None;
    };
    let variant = master.select(None)?.clone();
    // The variant's media playlist tells the container: an `#EXT-X-MAP` init
    // segment means fMP4 / CMAF (fan out via Mp4DemuxN, tracks from the init's
    // moov), otherwise muxed MPEG-TS (fan out via TsDemuxN, ports from the first
    // segment's PMT).
    let media = HlsMedia::fetch(crate::fetch::resolve_url(&source_url, &variant.uri))?;
    Some(HlsPlaylists {
        source_url,
        master,
        variant,
        media,
    })
}

#[cfg(feature = "hls")]
impl HlsPlaylists {
    /// The `#EXT-X-MAP` init segment of an fMP4 / CMAF variant, or `None` for a
    /// muxed MPEG-TS variant (no map) or a failed fetch.
    fn init_segment(&self) -> Option<Vec<u8>> {
        block_on_own_thread(|| async {
            let client = reqwest::Client::new();
            crate::hlssrc::init_segment_bytes(&client, &self.media.url, &self.media.playlist).await
        })
        .ok()?
        .ok()?
    }

    // CODECS names a codec once however many tracks carry it, so the ports come from the PMT
    fn first_segment(&self) -> Option<Vec<u8>> {
        block_on_own_thread(|| async {
            let client = reqwest::Client::new();
            crate::hlssrc::first_segment_clear_bytes(&client, &self.media.url, &self.media.playlist)
                .await
        })
        .ok()?
        .ok()
    }

    /// One `HlsSrc` on the master, the demuxer for the chosen variant's
    /// packaging, and a port per routable stream. `None` when the
    /// variant carries no routable stream, or when its fMP4 init segment or
    /// first MPEG-TS segment does not fetch. The two packagings are the
    /// network-free [`hls_fmp4_uri_fanout`] / [`hls_ts_uri_fanout`]; the fetch
    /// is here.
    fn fanout(&self) -> Option<UriFanout> {
        if self.media.playlist.first_init_segment().is_some() {
            return hls_fmp4_uri_fanout(&self.source_url, &self.init_segment()?);
        }
        hls_ts_uri_fanout(&self.source_url, &self.first_segment()?)
    }

    // `None` for audio muxed into the variant
    fn audio_url(&self, hints: &StreamHints) -> Option<String> {
        resolve_rendition(
            &self.master,
            &self.source_url,
            self.variant.audio_group.as_deref(),
            crate::hls::MediaType::Audio,
            hints.audio_language.as_deref(),
        )
    }

    // the variant's video, and `audio_url`'s audio from a second source in time with it
    fn separate_audio_fanouts(&self, audio_url: String) -> Option<[UriFanout; 2]> {
        use crate::hlssrc::{HlsSrc, SharedPlaylistClock};

        let audio = HlsMedia::fetch(audio_url)?;
        let first = [self.media.first_media()?, audio.first_media()?];
        let clock = match self.media.playlist.end_list && audio.playlist.end_list {
            true => SharedPlaylistClock::of_complete_playlists(&first),
            false => SharedPlaylistClock::default(),
        };
        let fanout = |url: &str, media: &crate::hlssrc::FirstMedia, content| {
            let (source_url, clock) = (url.to_string(), clock.clone());
            segmented_fanout(
                url,
                media.encoding,
                &media.bytes,
                Some(content),
                move || Box::new(HlsSrc::new(&source_url).with_shared_clock(clock.clone())),
            )
        };
        Some([
            fanout(&self.source_url, &first[0], StreamType::Video)?,
            fanout(&audio.url, &first[1], StreamType::Audio)?,
        ])
    }
}

/// The open-ported fan-out of a muxed MPEG-TS HLS variant, the
/// `fallbacksrc` sibling of [`build_hls_ts_fanout`]: one `HlsSrc` on the master
/// into one `TsDemuxN`, a port per forwardable stream the variant's first
/// segment carries, pinned to its PID. A rendition with its own playlist is not
/// in that segment and needs a second source, which one fan-out cannot hold, so
/// a separate-audio variant yields the video port alone and the caller falls
/// back to single-stream. `None` when the segment carries no forwardable
/// stream. Network-free assembly.
#[cfg(feature = "hls")]
pub fn hls_ts_uri_fanout(source_url: &str, first_segment: &[u8]) -> Option<UriFanout> {
    let url = source_url.to_string();
    ts_segment_fanout(first_segment, None, move || {
        Box::new(crate::hlssrc::HlsSrc::new(&url))
    })
}

// a source of segments behind a demuxer for the streams of `content`, all of them for None, or None without any
#[cfg(any(feature = "hls", feature = "dash"))]
fn segmented_fanout(
    location: &str,
    encoding: ByteStreamEncoding,
    first_bytes: &[u8],
    content: Option<StreamType>,
    make_source: impl Fn() -> Box<dyn DynSourceLoop> + Send + 'static,
) -> Option<UriFanout> {
    match encoding {
        ByteStreamEncoding::MpegTs => ts_segment_fanout(first_bytes, content, make_source),
        _ => init_segment_fanout(location, first_bytes, content, make_source),
    }
}

#[cfg(any(feature = "hls", feature = "dash"))]
fn ts_segment_fanout(
    first_segment: &[u8],
    content: Option<StreamType>,
    make_source: impl Fn() -> Box<dyn DynSourceLoop> + Send + 'static,
) -> Option<UriFanout> {
    let mut infos = crate::tsdemux::forwardable_streams(&mut ts_demuxer_from_prefix(first_segment));
    infos.retain(|info| content.is_none_or(|content| StreamType::of(&info.caps) == content));
    if infos.is_empty() {
        return None;
    }
    let ports: Vec<UriFanoutPort> = infos
        .iter()
        .map(|info| uncropped_port(info.caps.clone(), info.video))
        .collect();
    Some(byte_fanout(
        make_source,
        ByteStreamEncoding::MpegTs,
        Box::new(crate::tsdemux::TsDemuxN::from_stream_infos(&infos)),
        &ports,
    ))
}

/// The open-ported fan-out of an fMP4 / CMAF HLS variant, the
/// `fallbacksrc` sibling of [`build_hls_fmp4_fanout`]: the tracks come from the
/// `#EXT-X-MAP` init segment's `moov`. `None` when the init carries no
/// forwardable track. Network-free assembly, unit-testable on an init segment.
#[cfg(feature = "hls")]
pub fn hls_fmp4_uri_fanout(source_url: &str, init: &[u8]) -> Option<UriFanout> {
    let url = source_url.to_string();
    init_segment_fanout(source_url, init, None, move || {
        Box::new(crate::hlssrc::HlsSrc::new(&url))
    })
}

#[cfg(any(feature = "hls", feature = "dash"))]
fn init_segment_fanout(
    location: &str,
    init: &[u8],
    content: Option<StreamType>,
    make_source: impl Fn() -> Box<dyn DynSourceLoop> + Send + 'static,
) -> Option<UriFanout> {
    let mut infos = crate::mp4demuxn::forwardable_streams(init);
    infos.retain(|info| content.is_none_or(|content| StreamType::of(&info.caps) == content));
    if infos.is_empty() {
        return None;
    }
    let av = mp4_ports(location, init, &infos);
    let ports: Vec<_> = infos
        .iter()
        .map(|i| crate::mp4demuxn::Mp4Port {
            track_id: i.track_id,
            caps: i.caps.clone(),
        })
        .collect();
    Some(byte_fanout(
        make_source,
        ByteStreamEncoding::IsoBmff,
        Box::new(crate::mp4demuxn::Mp4DemuxN::new(ports)),
        &av,
    ))
}

#[cfg(feature = "dash")]
fn mpd_source(uri: &str) -> Option<DashSrc> {
    names_mpd(&Uri::parse(uri)?).then(|| DashSrc::new(uri))
}

#[cfg(feature = "dash")]
fn dash_first_media(source: DashSrc) -> Vec<FirstMedia> {
    block_on_own_thread(|| crate::dashsrc::first_media(source))
        .ok()
        .and_then(Result::ok)
        .unwrap_or_default()
}

// None also for an encrypted stream, whose keys can come from the license server the MPD names during the run
#[cfg(feature = "dash")]
pub fn dash_streams(uri: &str, props: &[(String, String)]) -> Option<ContainerStreams> {
    let mut source = mpd_source(uri)?;
    apply_props(&mut source, DASHSRC, props).ok()?;
    let content = source.content;
    let media = dash_first_media(source)
        .into_iter()
        .find(|media| media.content == content)?;
    match media.encoding {
        ByteStreamEncoding::MpegTs => ts_streams(&media.bytes),
        _ => movie_streams(uri, &media.bytes),
    }
    .filter(|listed| listed.streams.iter().all(|stream| !stream.encrypted))
}

// a separate audio AdaptationSet plays from a second source
#[cfg(feature = "dash")]
fn dash_fanouts(uri: &str) -> Vec<UriFanout> {
    let first_media = mpd_source(uri).map(dash_first_media).unwrap_or_default();
    let origin = (first_media.len() > 1).then(crate::adaptiveseek::SharedOrigin::default);
    let mut fanouts: Vec<UriFanout> = Vec::new();
    for media in first_media {
        let has_audio = fanouts
            .iter()
            .flat_map(|fanout| &fanout.ports)
            .any(|port| port.stream_type == StreamType::Audio);
        if has_audio {
            break;
        }
        let (url, content, origin) = (uri.to_string(), media.content, origin.clone());
        fanouts.extend(segmented_fanout(
            uri,
            media.encoding,
            &media.bytes,
            None,
            move || {
                let mut source = DashSrc::new(&*url);
                if let Some(origin) = origin.clone() {
                    source = source.with_shared_origin(origin);
                }
                if let Some(content) = content {
                    source = source.with_content(content);
                }
                Box::new(source)
            },
        ));
    }
    fanouts
}

#[cfg(any(feature = "hls", feature = "dash"))]
fn join_sources(fanouts: impl IntoIterator<Item = UriFanout>) -> Option<UriFanout> {
    let mut fanouts = fanouts.into_iter();
    let mut first = fanouts.next()?;
    first.other_sources = fanouts.collect();
    Some(first)
}

#[cfg(feature = "dash")]
pub fn dash_uri_fanout(_reg: &Registry, uri: &str) -> Result<Option<UriFanout>, ParseError> {
    Ok(join_sources(dash_fanouts(uri)))
}

#[cfg(feature = "dash")]
pub fn dash_playbin(
    reg: &Registry,
    sinks: &PlaybinSinks<'_>,
    uri: &str,
) -> Result<Option<Graph<GraphNode>>, ParseError> {
    merge_av_fanouts(reg, sinks, dash_fanouts(uri))
}

#[cfg(feature = "hls")]
pub fn hls_playbin(
    reg: &Registry,
    sinks: &PlaybinSinks<'_>,
    uri: &str,
) -> Result<Option<Graph<GraphNode>>, ParseError> {
    let Some(parsed) = Uri::parse(uri) else {
        return Ok(None);
    };
    if parsed.rest.is_empty() {
        return Ok(None);
    }
    let (url_rest, hints) = stream_hints(parsed.rest);
    let Some(playlists) = hls_url(parsed.scheme, url_rest).and_then(hls_playlists) else {
        return Ok(None);
    };
    let HlsPlaylists {
        source_url,
        master,
        variant,
        media,
        ..
    } = &playlists;
    let audio_url = playlists.audio_url(&hints);
    let separate_audio = |audio_url: String| {
        let fanouts = playlists.separate_audio_fanouts(audio_url);
        merge_av_fanouts(reg, sinks, fanouts.into_iter().flatten())
    };
    if media.playlist.first_init_segment().is_some() {
        let Some(init) = playlists.init_segment() else {
            return Ok(None);
        };
        // An explicit `#closed-captions=` overlays the in-SEI captions onto the
        // fMP4 video (M436), the HLS analog of the file hooks' caption auto-plug.
        if let Some(cc) = hints.closed_captions {
            if let Some(g) = build_hls_fmp4_cc_overlay(reg, sinks, source_url, &init, cc)? {
                return Ok(Some(g));
            }
        }
        return match audio_url {
            Some(audio_url) => separate_audio(audio_url),
            None => build_hls_fmp4_fanout(reg, sinks, source_url, &init),
        };
    }
    let streams = crate::hlssrc::variant_streams(master, variant);
    // Resolve the chosen renditions (M418 language pick): a SUBTITLES WebVTT
    // rendition and/or a separate audio rendition, each absolute and `None` when the
    // variant binds no such group (or the rendition is muxed-in, no own `URI`). The
    // pair decides the graph shape below.
    let subtitle_url = resolve_rendition(
        master,
        source_url,
        variant.subtitles_group.as_deref(),
        crate::hls::MediaType::Subtitles,
        hints.subtitle_language.as_deref(),
    );

    // An explicit `#closed-captions=` request overlays the in-SEI captions (M436),
    // the HLS analog of the file hooks' caption auto-plug. Captions and subtitles
    // share the single overlay text pad, so an explicit caption request wins over a
    // subtitle rendition (matching the MKV / TS / MP4 hooks). The fMP4 variant is
    // handled above; here the variant is muxed TS, with an optional separate audio
    // rendition.
    if let Some(cc) = hints.closed_captions {
        if let Some(a) = &audio_url {
            if let Some(g) = build_hls_separate_cc_overlay(reg, sinks, source_url, &streams, a, cc)?
            {
                return Ok(Some(g));
            }
        } else if let Some(g) = build_hls_ts_cc_overlay(reg, sinks, source_url, &streams, cc)? {
            return Ok(Some(g));
        }
    }
    // Separate audio + SUBTITLES renditions: the three-source overlay, video from
    // the variant's TS, audio + subtitle each its own rendition source (M420).
    if let (Some(a), Some(s)) = (&audio_url, &subtitle_url) {
        if let Some(g) =
            build_hls_separate_subtitle_overlay(reg, sinks, source_url, &streams, a, s)?
        {
            return Ok(Some(g));
        }
    }
    // A SUBTITLES rendition with muxed A/V (no separate audio): overlay the chosen
    // rendition onto the video (M419, the cross-source join).
    if audio_url.is_none() {
        if let Some(s) = &subtitle_url {
            if let Some(g) = build_hls_subtitle_overlay(reg, sinks, source_url, &streams, s)? {
                return Ok(Some(g));
            }
        }
    }
    // A separate audio rendition (no subtitle): the two-source A/V fan-out, the
    // variant carries video, the audio is a distinct rendition (M397).
    if let Some(audio_url) = audio_url {
        return separate_audio(audio_url);
    }
    let Some(first_segment) = playlists.first_segment() else {
        return Ok(None);
    };
    build_hls_ts_fanout(reg, sinks, source_url, &first_segment)
}

/// The lone-`fallbacksrc` URI fan-out hook for HLS, the open-ported
/// sibling of [`hls_playbin`]: probe the master and carry the chosen variant's
/// muxed MPEG-TS or fMP4 streams as demux ports, so each gets its own
/// `fallbackswitch` and sink. Declines (`Ok(None)`) a URI that names no HLS
/// playlist, a failed probe, and a variant with no routable muxed stream. A separate audio
/// rendition is one of the fan-out's `other_sources`, which `fallbacksrc` leaves
/// out. `#subtitle-lang=` and `#closed-captions=` are ignored, there is no
/// overlay on this path. Network-coupled, like [`hls_playbin`].
#[cfg(feature = "hls")]
pub fn hls_uri_fanout(_reg: &Registry, uri: &str) -> Result<Option<UriFanout>, ParseError> {
    let Some(parsed) = Uri::parse(uri) else {
        return Ok(None);
    };
    if parsed.rest.is_empty() {
        return Ok(None);
    }
    let (url_rest, hints) = stream_hints(parsed.rest);
    Ok(hls_url(parsed.scheme, url_rest)
        .and_then(hls_playlists)
        .and_then(|playlists| match playlists.audio_url(&hints) {
            Some(audio_url) => join_sources(playlists.separate_audio_fanouts(audio_url)?),
            None => playlists.fanout(),
        }))
}

#[cfg(all(test, feature = "hls"))]
mod stream_hint_tests {
    use super::{parse_cc_source, stream_hints};

    #[test]
    fn parses_language_hints_from_the_uri_fragment() {
        let (url, hints) = stream_hints("host/master.m3u8#audio-lang=fr&subtitle-lang=en");
        assert_eq!(url, "host/master.m3u8");
        assert_eq!(hints.audio_language.as_deref(), Some("fr"));
        assert_eq!(hints.subtitle_language.as_deref(), Some("en"));
        assert!(hints.closed_captions.is_none());

        let (_, hints) = stream_hints("h/x.m3u8#text-lang=de");
        assert_eq!(hints.audio_language, None);
        assert_eq!(hints.subtitle_language.as_deref(), Some("de"));
        assert!(hints.closed_captions.is_none());

        let (url, hints) = stream_hints("h/x.m3u8#audio-lang=fr&closed-captions=cc1");
        assert_eq!(url, "h/x.m3u8");
        assert_eq!(hints.audio_language.as_deref(), Some("fr"));
        assert_eq!(hints.closed_captions, parse_cc_source("cc1"));
        let (_, hints) = stream_hints("h/x.m3u8#cc=service-2");
        assert_eq!(hints.closed_captions, parse_cc_source("service-2"));

        let (url, hints) = stream_hints("h/x.m3u8");
        assert_eq!(url, "h/x.m3u8");
        assert!(hints.audio_language.is_none() && hints.subtitle_language.is_none());
        assert!(hints.closed_captions.is_none());
    }
}
