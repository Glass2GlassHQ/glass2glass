// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use std::fs;
use std::path::Path;

use g2g_core::log::{short_type_name, LogName, LogSource};
use g2g_core::{
    g2g_error, AsyncElement, ByteStreamEncoding, Caps, CapsConstraint, CapsSet, ConfigureOutcome,
    ElementMetadata, G2gError, MultiInputElement, OutputSink, PipelinePacket, PropError, PropKind,
    PropValue, PropertySpec, TextFormat,
};

use crate::filesink::path_io_err;
use crate::hls::{write_master, MasterPlaylist, MediaType, Rendition, Variant};
use crate::hlssink::HlsSink;
#[cfg(feature = "http-server")]
use crate::hlssink::{basename, PLAYLIST_CONTENT_TYPE};
use crate::mp4box::{find_box, sample_entries, sample_entry_info, SampleEntryInfo};
use crate::padprop::split_pad_name;

#[cfg(feature = "http-server")]
const HTTP_DEFAULT_ADDRESS: &str = "localhost";

// the input's media playlist is a variant when `rendition` is None, else an EXT-X-MEDIA rendition
#[derive(Debug, Clone, Default)]
struct StreamSettings {
    uri: String,
    // 0 writes the measured peak segment bit rate
    bandwidth: u64,
    rendition: Option<MediaType>,
    group_id: String,
    name: String,
    language: String,
    default: bool,
    autoselect: bool,
    audio_group: String,
    subtitles_group: String,
}

impl StreamSettings {
    // a subtitle rendition takes timed text cues and writes WebVTT segments, every other input a CMAF track file
    fn input_caps(&self) -> Caps {
        match self.rendition {
            Some(MediaType::Subtitles) => Caps::Text {
                format: TextFormat::Utf8,
            },
            _ => Caps::ByteStream {
                encoding: ByteStreamEncoding::IsoBmff,
            },
        }
    }

    fn segment_extension(&self) -> &'static str {
        match self.rendition {
            Some(MediaType::Subtitles) => "vtt",
            _ => "m4s",
        }
    }

    fn playlist_name(&self, input: usize) -> String {
        if self.uri.is_empty() {
            return alloc::format!("stream_{input}.m3u8");
        }
        self.uri.clone()
    }
}

fn non_empty(text: &str) -> Option<String> {
    (!text.is_empty()).then(|| String::from(text))
}

#[derive(Debug)]
pub struct HlsMultivariantSink {
    multivariant_playlist_location: String,
    target_duration_secs: u64,
    playlist_length: u64,
    max_files: u64,
    key_uri: String,
    fairplay_key_uri: String,
    // LL-HLS parts for the CMAF inputs, 0 for none
    part_target_ms: u64,
    settings: Vec<StreamSettings>,
    // built at each input's first configure, once every property is set
    streams: Vec<Option<HlsSink>>,
    written_multivariant: String,
    log_name: LogName,
    #[cfg(feature = "http-server")]
    http_address: String,
    // `None` serves nothing, `Some(0)` lets the OS pick the port
    #[cfg(feature = "http-server")]
    http_port: Option<u16>,
    #[cfg(feature = "http-server")]
    file_server: Option<crate::httpserver::FileServer>,
}

impl HlsMultivariantSink {
    pub fn new(inputs: usize) -> Self {
        Self {
            multivariant_playlist_location: String::from("multivariant.m3u8"),
            target_duration_secs: 15,
            playlist_length: 5,
            max_files: 10,
            key_uri: String::new(),
            fairplay_key_uri: String::new(),
            part_target_ms: 0,
            settings: alloc::vec![StreamSettings::default(); inputs],
            streams: (0..inputs).map(|_| None).collect(),
            written_multivariant: String::new(),
            log_name: LogName::default(),
            #[cfg(feature = "http-server")]
            http_address: String::from(HTTP_DEFAULT_ADDRESS),
            #[cfg(feature = "http-server")]
            http_port: None,
            #[cfg(feature = "http-server")]
            file_server: None,
        }
    }

    #[cfg(feature = "http-server")]
    pub fn http_port(&self) -> Option<u16> {
        self.file_server.as_ref().map(|server| server.port())
    }

    fn sibling_path(&self, name: &str) -> String {
        Path::new(&self.multivariant_playlist_location)
            .with_file_name(name)
            .to_string_lossy()
            .into_owned()
    }

    // RFC 8216 4.3.4.1.1: every group a variant names holds renditions, and names are unique in a group
    fn check_settings(&self) -> Result<(), G2gError> {
        let refuse = |reason: String| {
            g2g_error!(self, "{reason}");
            G2gError::CapsMismatch
        };
        if self.settings.iter().all(|s| s.rendition.is_some()) {
            return Err(refuse(String::from("no input is a variant")));
        }
        for (input, settings) in self.settings.iter().enumerate() {
            if settings.rendition.is_some()
                && (settings.group_id.is_empty() || settings.name.is_empty())
            {
                return Err(refuse(alloc::format!(
                    "input {input}: a rendition needs group-id and name"
                )));
            }
            let duplicate = self.settings[..input].iter().any(|earlier| {
                earlier.rendition.is_some()
                    && earlier.group_id == settings.group_id
                    && earlier.name == settings.name
            });
            if settings.rendition.is_some() && duplicate {
                return Err(refuse(alloc::format!(
                    "input {input}: another rendition in group {} is named {}",
                    settings.group_id,
                    settings.name
                )));
            }
            let groups = [
                (MediaType::Audio, &settings.audio_group),
                (MediaType::Subtitles, &settings.subtitles_group),
            ];
            for (media_type, group) in groups {
                let has_rendition = self
                    .settings
                    .iter()
                    .any(|other| other.rendition == Some(media_type) && other.group_id == *group);
                if !group.is_empty() && !has_rendition {
                    return Err(refuse(alloc::format!(
                        "input {input}: group {group} has no rendition"
                    )));
                }
            }
        }
        Ok(())
    }

    fn stream_sink(&self, input: usize) -> Result<HlsSink, G2gError> {
        let settings = &self.settings[input];
        let playlist = settings.playlist_name(input);
        let stem = playlist.strip_suffix(".m3u8").unwrap_or(&playlist);
        let extension = settings.segment_extension();
        let mut sink = HlsSink::new(self.sibling_path(&alloc::format!("{stem}_%05d.{extension}")))
            .with_playlist_location(self.sibling_path(&playlist))
            .with_init_location(self.sibling_path(&alloc::format!("{stem}_init.mp4")))
            .with_target_duration(self.target_duration_secs)
            .with_playlist_length(self.playlist_length)
            .with_max_files(self.max_files);
        sink.set_property("key-uri", PropValue::Str(self.key_uri.clone()))
            .map_err(|_| G2gError::CapsMismatch)?;
        sink.set_property(
            "fairplay-key-uri",
            PropValue::Str(self.fairplay_key_uri.clone()),
        )
        .map_err(|_| G2gError::CapsMismatch)?;
        // WebVTT segments have no parts
        if settings.rendition != Some(MediaType::Subtitles) {
            sink.set_property("part-target", PropValue::Uint(self.part_target_ms))
                .map_err(|_| G2gError::CapsMismatch)?;
        }
        #[cfg(feature = "http-server")]
        if let Some(server) = &self.file_server {
            sink = sink.with_publisher(server.publisher().clone());
        }
        Ok(sink)
    }

    // None until every input has written a segment, since BANDWIDTH and CODECS come from them
    fn multivariant(&self) -> Result<Option<MasterPlaylist>, G2gError> {
        let mut entries = Vec::new();
        for (sink, settings) in self.streams.iter().zip(&self.settings) {
            let Some(sink) = sink.as_ref().filter(|sink| sink.segments_written() > 0) else {
                return Ok(None);
            };
            // WebVTT segments have no sample entry, and CODECS names none for them
            let entry = match settings.rendition {
                Some(MediaType::Subtitles) => None,
                _ => {
                    let moov =
                        find_box(sink.init_segment(), b"moov").ok_or(G2gError::CapsMismatch)?;
                    let trak = find_box(moov, b"trak").ok_or(G2gError::CapsMismatch)?;
                    let entries_box = sample_entries(trak).ok_or(G2gError::CapsMismatch)?;
                    Some(sample_entry_info(entries_box)?)
                }
            };
            entries.push((entry, sink.peak_bits_per_second()));
        }
        let codecs = |entry: &Option<SampleEntryInfo>| match entry {
            Some(
                SampleEntryInfo::Video { codecs, .. }
                | SampleEntryInfo::Audio { codecs, .. }
                | SampleEntryInfo::Text { codecs },
            ) => Some(codecs.clone()),
            None => None,
        };
        let mut playlist = MasterPlaylist {
            variants: Vec::new(),
            renditions: Vec::new(),
            session_keys: Vec::new(),
        };
        for sink in self.streams.iter().flatten() {
            for key in sink.segment_keys() {
                if !playlist.session_keys.contains(key) {
                    playlist.session_keys.push(key.clone());
                }
            }
        }
        for (input, settings) in self.settings.iter().enumerate() {
            let (entry, peak_bits_per_second) = &entries[input];
            let uri = settings.playlist_name(input);
            if let Some(media_type) = settings.rendition {
                playlist.renditions.push(Rendition {
                    media_type,
                    group_id: settings.group_id.clone(),
                    name: settings.name.clone(),
                    language: non_empty(&settings.language),
                    uri: Some(uri),
                    default: settings.default,
                    autoselect: settings.autoselect,
                });
                continue;
            }
            // RFC 8216 4.3.4.2: CODECS lists every format of the variant and of the renditions it names
            let mut variant_codecs: Vec<String> = codecs(entry).into_iter().collect();
            for (other, (other_entry, _)) in self.settings.iter().zip(&entries) {
                let in_named_group = match other.rendition {
                    Some(MediaType::Audio) => other.group_id == settings.audio_group,
                    Some(MediaType::Subtitles) => other.group_id == settings.subtitles_group,
                    _ => false,
                };
                let other_codecs = codecs(other_entry).filter(|_| in_named_group);
                if let Some(other_codecs) = other_codecs {
                    if !variant_codecs.contains(&other_codecs) {
                        variant_codecs.push(other_codecs);
                    }
                }
            }
            let resolution = match entry {
                Some(SampleEntryInfo::Video { width, height, .. }) => {
                    Some((u32::from(*width), u32::from(*height)))
                }
                _ => None,
            };
            playlist.variants.push(Variant {
                bandwidth: match settings.bandwidth {
                    0 => *peak_bits_per_second,
                    declared => declared,
                },
                resolution,
                codecs: Some(variant_codecs.join(",")),
                uri,
                audio_group: non_empty(&settings.audio_group),
                subtitles_group: non_empty(&settings.subtitles_group),
                video_group: None,
            });
        }
        Ok(Some(playlist))
    }

    // rewritten while a measured BANDWIDTH grows, through a rename so a reader never sees half of it
    fn write_multivariant(&mut self) -> Result<(), G2gError> {
        let Some(playlist) = self.multivariant()? else {
            return Ok(());
        };
        let text = write_master(&playlist);
        if text == self.written_multivariant {
            return Ok(());
        }
        let path = &self.multivariant_playlist_location;
        let staging = alloc::format!("{path}.tmp");
        let io_err = |op, path: &str, e| path_io_err(short_type_name::<Self>(), op, path, e);
        fs::write(&staging, &text).map_err(|e| io_err("write", &staging, e))?;
        fs::rename(&staging, path).map_err(|e| io_err("rename", path, e))?;
        #[cfg(feature = "http-server")]
        if let Some(server) = &self.file_server {
            server
                .publisher()
                .publish(basename(path), path, PLAYLIST_CONTENT_TYPE);
        }
        self.written_multivariant = text;
        Ok(())
    }

    fn set_stream_property(
        &mut self,
        input: usize,
        knob: &str,
        value: PropValue,
    ) -> Result<(), PropError> {
        let settings = self.settings.get_mut(input).ok_or(PropError::Value)?;
        let text = || Ok::<String, PropError>(String::from(value.as_str().ok_or(PropError::Type)?));
        let flag = || value.as_bool().ok_or(PropError::Type);
        match knob {
            "uri" => settings.uri = text()?,
            "bandwidth" => settings.bandwidth = value.as_uint().ok_or(PropError::Type)?,
            "rendition" => {
                settings.rendition = match value.as_str().ok_or(PropError::Type)? {
                    "" => None,
                    "audio" => Some(MediaType::Audio),
                    "subtitles" => Some(MediaType::Subtitles),
                    _ => return Err(PropError::Value),
                }
            }
            "group-id" => settings.group_id = text()?,
            "name" => settings.name = text()?,
            "language" => settings.language = text()?,
            "default" => settings.default = flag()?,
            "autoselect" => settings.autoselect = flag()?,
            "audio-group" => settings.audio_group = text()?,
            "subtitles-group" => settings.subtitles_group = text()?,
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn stream_property(&self, input: usize, knob: &str) -> Option<PropValue> {
        let settings = self.settings.get(input)?;
        let text = |text: &String| Some(PropValue::Str(text.clone()));
        match knob {
            "uri" => text(&settings.uri),
            "bandwidth" => Some(PropValue::Uint(settings.bandwidth)),
            "rendition" => Some(PropValue::Str(String::from(match settings.rendition {
                Some(MediaType::Audio) => "audio",
                Some(MediaType::Subtitles) => "subtitles",
                _ => "",
            }))),
            "group-id" => text(&settings.group_id),
            "name" => text(&settings.name),
            "language" => text(&settings.language),
            "default" => Some(PropValue::Bool(settings.default)),
            "autoselect" => Some(PropValue::Bool(settings.autoselect)),
            "audio-group" => text(&settings.audio_group),
            "subtitles-group" => text(&settings.subtitles_group),
            _ => None,
        }
    }
}

impl MultiInputElement for HlsMultivariantSink {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn set_instance_name(&mut self, name: String) {
        self.log_name.set_instance(name);
    }

    fn set_log_category(&mut self, category: String) {
        self.log_name.set_category(category);
    }

    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        g2g_core::memory::DomainSet::only(g2g_core::memory::MemoryDomainKind::System)
    }

    fn input_count(&self) -> usize {
        self.settings.len()
    }

    fn intercept_caps(&self, input: usize, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        if *upstream_caps != self.settings[input].input_caps() {
            return Err(G2gError::CapsMismatch);
        }
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_input(&self, input: usize) -> CapsConstraint<'_> {
        CapsConstraint::Accepts(CapsSet::one(self.settings[input].input_caps()))
    }

    fn configure_pipeline(
        &mut self,
        input: usize,
        absolute_caps: &Caps,
    ) -> Result<ConfigureOutcome, G2gError> {
        if *absolute_caps != self.settings[input].input_caps() {
            return Err(G2gError::CapsMismatch);
        }
        self.check_settings()?;
        #[cfg(feature = "http-server")]
        if let (Some(port), None) = (self.http_port, &self.file_server) {
            self.file_server = Some(crate::httpserver::FileServer::bind(
                &self.http_address,
                port,
            )?);
        }
        if self.streams[input].is_none() {
            self.streams[input] = Some(self.stream_sink(input)?);
        }
        let sink = self.streams[input]
            .as_mut()
            .ok_or(G2gError::NotConfigured)?;
        sink.configure_pipeline(absolute_caps)
    }

    fn output_caps(&self) -> Result<Caps, G2gError> {
        Ok(Caps::ByteStream {
            encoding: ByteStreamEncoding::IsoBmff,
        })
    }

    fn is_terminal(&self) -> bool {
        true
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "HLS multivariant sink",
            "Sink/File",
            "Segments CMAF track files into HLS media playlists and writes the multivariant playlist naming them",
            crate::AARON_BOXER,
        )
    }

    fn process<'a>(
        &'a mut self,
        input: usize,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            #[cfg(feature = "http-server")]
            if let Some(server) = &mut self.file_server {
                server.start()?;
            }
            if let PipelinePacket::CapsChanged(caps) = &packet {
                if *caps != self.settings[input].input_caps() {
                    return Err(G2gError::CapsMismatch);
                }
            }
            self.streams[input]
                .as_mut()
                .ok_or(G2gError::NotConfigured)?
                .process(packet, out)
                .await?;
            self.write_multivariant()
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        HLSMULTIVARIANTSINK_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        if let Some((input, knob)) = split_pad_name(name) {
            return self.set_stream_property(input, knob, value);
        }
        match name {
            "multivariant-playlist-location" => {
                self.multivariant_playlist_location = value.as_str().ok_or(PropError::Type)?.into()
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
            "part-target" => self.part_target_ms = value.as_uint().ok_or(PropError::Type)?,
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
        if let Some((input, knob)) = split_pad_name(name) {
            return self.stream_property(input, knob);
        }
        match name {
            "multivariant-playlist-location" => {
                Some(PropValue::Str(self.multivariant_playlist_location.clone()))
            }
            "target-duration" => Some(PropValue::Uint(self.target_duration_secs)),
            "playlist-length" => Some(PropValue::Uint(self.playlist_length)),
            "max-files" => Some(PropValue::Uint(self.max_files)),
            "key-uri" => Some(PropValue::Str(self.key_uri.clone())),
            "fairplay-key-uri" => Some(PropValue::Str(self.fairplay_key_uri.clone())),
            "part-target" => Some(PropValue::Uint(self.part_target_ms)),
            #[cfg(feature = "http-server")]
            "http-address" => Some(PropValue::Str(self.http_address.clone())),
            #[cfg(feature = "http-server")]
            "http-port" => Some(PropValue::Uint(u64::from(self.http_port.unwrap_or(0)))),
            _ => None,
        }
    }
}

impl LogSource for HlsMultivariantSink {
    fn log_category(&self) -> &'static str {
        short_type_name::<Self>()
    }

    fn log_instance(&self) -> Option<&str> {
        self.log_name.instance()
    }

    fn log_category_override(&self) -> Option<&str> {
        self.log_name.category()
    }
}

// the properties table is &'static, so the per-input settings are spelled out for inputs 0 to 7
macro_rules! hlsmultivariantsink_props {
    ([$($i:literal)*]) => {
        &[
            PropertySpec::new(
                "multivariant-playlist-location",
                PropKind::Str,
                "path of the multivariant playlist; media playlists and segments go beside it",
            )
            .with_default("multivariant.m3u8"),
            PropertySpec::new(
                "target-duration",
                PropKind::Uint,
                "target segment duration in seconds",
            )
            .with_default("15"),
            PropertySpec::new(
                "playlist-length",
                PropKind::Uint,
                "segments listed in each media playlist (0 = all)",
            )
            .with_default("5"),
            PropertySpec::new(
                "max-files",
                PropKind::Uint,
                "segment files kept on disk per input (0 = all)",
            )
            .with_default("10"),
            PropertySpec::new(
                "key-uri",
                PropKind::Str,
                "URI of the content key for encrypted inputs, the identity #EXT-X-KEY (empty = not written)",
            ),
            PropertySpec::new(
                "fairplay-key-uri",
                PropKind::Str,
                "FairPlay key URI (skd://...) for cbcs-encrypted inputs (empty = not written)",
            ),
            PropertySpec::new(
                "part-target",
                PropKind::Uint,
                "LL-HLS part target in milliseconds for the CMAF inputs (0 = no parts)",
            )
            .with_default("0"),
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
                "serve every playlist and segment over HTTP on this port (0 = no server)",
            )
            .with_default("0")
            .with_range("0", "65535"),
            $(
                PropertySpec::new(
                    concat!("sink", $i, "-uri"),
                    PropKind::Str,
                    concat!("input ", $i, ": media playlist name (empty = stream_", $i, ".m3u8)"),
                ),
                PropertySpec::new(
                    concat!("sink", $i, "-bandwidth"),
                    PropKind::Uint,
                    concat!("input ", $i, ": variant BANDWIDTH in bits/second (0 = measured peak)"),
                )
                .with_default("0"),
                PropertySpec::new(
                    concat!("sink", $i, "-rendition"),
                    PropKind::Str,
                    concat!("input ", $i, ": audio or subtitles makes it an EXT-X-MEDIA rendition (empty = variant)"),
                ),
                PropertySpec::new(
                    concat!("sink", $i, "-group-id"),
                    PropKind::Str,
                    concat!("input ", $i, ": rendition GROUP-ID"),
                ),
                PropertySpec::new(
                    concat!("sink", $i, "-name"),
                    PropKind::Str,
                    concat!("input ", $i, ": rendition NAME"),
                ),
                PropertySpec::new(
                    concat!("sink", $i, "-language"),
                    PropKind::Str,
                    concat!("input ", $i, ": rendition LANGUAGE"),
                ),
                PropertySpec::new(
                    concat!("sink", $i, "-default"),
                    PropKind::Bool,
                    concat!("input ", $i, ": rendition DEFAULT=YES"),
                )
                .with_default("false"),
                PropertySpec::new(
                    concat!("sink", $i, "-autoselect"),
                    PropKind::Bool,
                    concat!("input ", $i, ": rendition AUTOSELECT=YES"),
                )
                .with_default("false"),
                PropertySpec::new(
                    concat!("sink", $i, "-audio-group"),
                    PropKind::Str,
                    concat!("input ", $i, ": AUDIO group the variant plays"),
                ),
                PropertySpec::new(
                    concat!("sink", $i, "-subtitles-group"),
                    PropKind::Str,
                    concat!("input ", $i, ": SUBTITLES group the variant offers"),
                ),
            )*
        ]
    };
}

static HLSMULTIVARIANTSINK_PROPS: &[PropertySpec] = hlsmultivariantsink_props!([0 1 2 3 4 5 6 7]);
