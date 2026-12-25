// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#[cfg(all(
    test,
    target_os = "linux",
    feature = "openh264",
    feature = "vulkan-video"
))]
extern crate alloc;

#[cfg(all(
    test,
    target_os = "linux",
    feature = "openh264",
    feature = "vulkan-video"
))]
#[path = "../../g2g-plugins/src/egl_library.rs"]
mod egl_library;
#[cfg(all(
    test,
    target_os = "linux",
    feature = "openh264",
    feature = "vulkan-video"
))]
#[path = "../../g2g-plugins/src/headlessgl.rs"]
mod headlessgl;

use std::collections::VecDeque;
#[cfg(all(target_os = "linux", feature = "vulkan-video"))]
use std::ffi::c_void;
use std::fmt;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use g2g_core::caps::{framerate_q16_period_ns, framerate_q16_to_fraction};
use g2g_core::element::DynAsyncElement;
use g2g_core::g2g_error;
use g2g_core::graph::{Graph, NodeId};
use g2g_core::log::Target;
use g2g_core::memory::MemoryDomainKind;
use g2g_core::runtime::{
    attach_seek, attach_seek_controller, is_raw_video, launch_quote, parse_chain, parse_launch,
    DecodebinError, GraphMutator, GraphNode, GraphNodeRef, LaunchFactory, ParseError,
    PipelineProgress, PlaybinSinks, Registry, RunBuilder, SeekController, SeekOutcome, SeekTicket,
    SourceLoop, StateController, UriFanoutPort,
};
use g2g_core::segment::Seek;
use g2g_core::state::PipelineState;
#[cfg(all(target_os = "linux", feature = "vulkan-video"))]
use g2g_core::{
    g2g_warn, runtime::ElementFactory, runtime::RankOverride, CapsSet, PadDirection, PadTemplate,
    PadTemplates,
};
use g2g_core::{Bus, BusMessage, Caps, TagList};
use g2g_plugins::clock::WallClock;
use g2g_plugins::edl::{parse_edl_uri, EdlError};
use g2g_plugins::launched::RunFailure;
use g2g_plugins::multifilesrc::MultiFileSrc;
use g2g_plugins::registry::default_registry;
use g2g_plugins::uridecodebin::{
    file_track_playbin, FileTrackPlaybin, PlaybinTrackSelection, PLAYBIN_MAX_DEPTH,
};

mod audio_delay;
mod audiosink;
pub mod capi;
mod caps_probe;
mod chapters;
mod controls;
mod demux_probe;
mod loops;
#[cfg(windows)]
mod millisecond_timer;
mod picture_filters;
mod playlist;
mod render;
mod run_reports;
mod scaling;
mod stream_end;
mod subtitles;
mod videosink;

pub use audiosink::{AudioOutputEvent, PcmBuffer};
pub use chapters::{Chapter, ChapterError};
pub use controls::AudioLevels;
pub use g2g_core::{AudioFormat, ChannelLayout, ChannelPosition, FrameTiming, StreamType};
#[cfg(feature = "ffmpeg")]
pub use g2g_plugins::ffmpegdec::Lowres;
pub use g2g_plugins::glnv12::GlTarget;
pub use g2g_plugins::software_render::SoftwareTarget;
pub use g2g_plugins::uridecodebin::{PlaybinTrack as Track, PlaybinTrackChoice as TrackChoice};
pub use g2g_plugins::videoscale::ScaleMethod;
pub use loops::AbLoopError;
pub use picture_filters::VideoFilterError;
pub use playlist::{EntryId, EntryMedia, PlaylistEntry, PlaylistError};
#[cfg(feature = "wgpu")]
pub use render::WgpuRenderContext;
pub use render::{GlRenderContext, Screenshot, SoftwareRenderContext};
pub use subtitles::SubtitleSlot;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

use audiosink::{AudioCallback, PlayerAudioSink, PLAYER_AUDIO_SINK, PLAYER_AUDIO_SINK_METADATA};
use caps_probe::CapsProbe;
use controls::{
    apply_controls, delay_embedded_subtitles, insert_audio_controls, ControlledNodes, Controls,
    LEVEL_METER,
};
use demux_probe::DemuxProbe;
#[cfg(feature = "vulkan-video")]
use g2g_plugins::gpu::GpuContext;
#[cfg(feature = "vulkan-video")]
use g2g_plugins::vulkanvideo::{
    MultiCodecDecodeDevice, VulkanVideoDec, VulkanVideoError, VULKANVIDEODEC_METADATA,
};
use loops::{Loops, PlayedSpan};
use picture_filters::{
    launch_chain, parse_filters, video_size_of, PictureFilter, VIDEO_PARAMS_PROBE,
};
use playlist::{Playlist, PlaylistWorker, RunStatus, Wake};
use run_reports::RunReports;
use scaling::PictureScaling;
use stream_end::{insert_end_probes, StreamEnds};
use subtitles::Subtitles;
#[cfg(all(target_os = "linux", feature = "vulkan-video"))]
use videosink::GL_SHARED_OR_SYSTEM_FRAMES;
#[cfg(feature = "vulkan-video")]
use videosink::GPU_OR_SYSTEM_FRAMES;
use videosink::{
    FrameSlot, PlayerVideoSink, PLAYER_VIDEO_SINK, PLAYER_VIDEO_SINK_METADATA, SYSTEM_FRAMES,
};

// matches g2g-launch, low latency without starving the source
const LINK_CAPACITY: usize = 4;
const PLAYER_BUS_CAPACITY: usize = 256;
const PROPERTY_POLL_INTERVAL: Duration = Duration::from_millis(50);

#[derive(Debug, Clone, Copy)]
pub enum Media<'a> {
    Uri(&'a str),
    LaunchLine(&'a str),
    ImageSequence(ImageSequence<'a>),
}

// one still file a frame, with a sound file cut to the frames' length
#[derive(Debug, Clone, Copy)]
pub struct ImageSequence<'a> {
    pub frames: &'a [PathBuf],
    pub frames_per_second: (u32, u32),
    pub sound: Option<&'a Path>,
}

// mpv's per-file options of the same names, a pause of None keeps the current state
#[derive(Debug, Clone, Copy, Default)]
pub struct LoadOptions {
    pub start: Option<Duration>,
    pub pause: Option<bool>,
}

// mpv's ao, where Discard is ao=null
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SoundOutput {
    #[default]
    Device,
    Discard,
}

impl SoundOutput {
    fn sink(self) -> &'static str {
        match self {
            SoundOutput::Device => "autoaudiosink",
            SoundOutput::Discard => "fakeaudiosink",
        }
    }
}

#[derive(Debug, Clone)]
enum AudioRoute {
    BuiltIn(SoundOutput),
    Host(AudioCallback),
}

impl AudioRoute {
    fn sink(&self) -> &'static str {
        match self {
            Self::BuiltIn(output) => output.sink(),
            Self::Host(_) => PLAYER_AUDIO_SINK,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VideoSize {
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DecodedVideo {
    size: VideoSize,
    memory: MemoryDomainKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioParams {
    pub sample_rate: u32,
    pub channel_count: u8,
    // unspecified when the stream names no speakers and the count has no conventional layout
    pub channel_layout: ChannelLayout,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OverlayRectangle {
    // pixels of the picture after the video filters
    pub x: i64,
    pub y: i64,
    pub width: i64,
    pub height: i64,
    pub colour: [u8; 3],
    // straight, not premultiplied
    pub alpha: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OsdDimensions {
    pub width: u32,
    pub height: u32,
    pub margin_left: u32,
    pub margin_top: u32,
    pub margin_right: u32,
    pub margin_bottom: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Property {
    Pause,
    TimePos,
    Duration,
    EofReached,
    // the decoder's picture size
    VideoParams,
    // the picture size after the video filters
    VideoOutParams,
    OsdDimensions,
    // the decoded audio, before it is converted for the device
    AudioParams,
    // frames per second of the video stream
    ContainerFps,
    // the picture size the container declares, before a decoder shrinks it, mpv's demux-w/h
    DemuxSize,
    // frames never shown, late past max-lateness or replaced before the host rendered them
    FrameDropCount,
    // frames shown after their deadline
    DelayedFrameCount,
    // frames per second over the last frame durations after the video filters
    EstimatedVfFps,
    // how far the demuxer has read past time-pos
    DemuxerCacheDuration,
    TrackList,
    Speed,
    Volume,
    Mute,
    Playlist,
    // the index of the entry that plays, mpv's playlist-pos
    PlaylistPos,
    LoopPlaylist,
    ChapterList,
    // the index of the chapter time-pos is in, None before the first one
    Chapter,
    LoopFile,
    AbLoop,
    AudioDelayNs,
    // the filter a picture is resized to the target with, mpv's scale
    ScaleMethod,
}

#[derive(Debug, Clone, PartialEq)]
pub enum PropertyChange {
    Pause(bool),
    TimePos(Option<Duration>),
    Duration(Option<Duration>),
    EofReached(bool),
    VideoParams(Option<VideoSize>),
    VideoOutParams(Option<VideoSize>),
    OsdDimensions(Option<OsdDimensions>),
    AudioParams(Option<AudioParams>),
    ContainerFps(Option<f64>),
    DemuxSize(Option<VideoSize>),
    FrameDropCount(u64),
    DelayedFrameCount(u64),
    EstimatedVfFps(Option<f64>),
    DemuxerCacheDuration(Option<Duration>),
    TrackList(Arc<[Track]>),
    Speed(f64),
    Volume(f64),
    Mute(bool),
    Playlist(Arc<[PlaylistEntry]>),
    PlaylistPos(Option<usize>),
    LoopPlaylist(bool),
    ChapterList(Arc<[Chapter]>),
    Chapter(Option<usize>),
    LoopFile(bool),
    AbLoop(Option<(Duration, Duration)>),
    AudioDelayNs(i64),
    ScaleMethod(ScaleMethod),
}

impl PropertyChange {
    fn property(&self) -> Property {
        match self {
            PropertyChange::Pause(_) => Property::Pause,
            PropertyChange::TimePos(_) => Property::TimePos,
            PropertyChange::Duration(_) => Property::Duration,
            PropertyChange::EofReached(_) => Property::EofReached,
            PropertyChange::DemuxSize(_) => Property::DemuxSize,
            PropertyChange::FrameDropCount(_) => Property::FrameDropCount,
            PropertyChange::DelayedFrameCount(_) => Property::DelayedFrameCount,
            PropertyChange::EstimatedVfFps(_) => Property::EstimatedVfFps,
            PropertyChange::DemuxerCacheDuration(_) => Property::DemuxerCacheDuration,
            PropertyChange::VideoParams(_) => Property::VideoParams,
            PropertyChange::VideoOutParams(_) => Property::VideoOutParams,
            PropertyChange::OsdDimensions(_) => Property::OsdDimensions,
            PropertyChange::AudioParams(_) => Property::AudioParams,
            PropertyChange::ContainerFps(_) => Property::ContainerFps,
            PropertyChange::TrackList(_) => Property::TrackList,
            PropertyChange::Speed(_) => Property::Speed,
            PropertyChange::Volume(_) => Property::Volume,
            PropertyChange::Mute(_) => Property::Mute,
            PropertyChange::Playlist(_) => Property::Playlist,
            PropertyChange::PlaylistPos(_) => Property::PlaylistPos,
            PropertyChange::LoopPlaylist(_) => Property::LoopPlaylist,
            PropertyChange::ChapterList(_) => Property::ChapterList,
            PropertyChange::Chapter(_) => Property::Chapter,
            PropertyChange::LoopFile(_) => Property::LoopFile,
            PropertyChange::AbLoop(_) => Property::AbLoop,
            PropertyChange::AudioDelayNs(_) => Property::AudioDelayNs,
            PropertyChange::ScaleMethod(_) => Property::ScaleMethod,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EndFile {
    Eof,
    Stop,
    Error(String),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    FileLoaded,
    EndFile(EndFile),
    Seek,
    PlaybackRestart,
    PropertyChange(PropertyChange),
    VideoReconfig,
    // posted ahead of FileLoaded
    EntryStarted(EntryId),
    // posted ahead of EndFile
    EntryEnded { entry: EntryId, end: EndFile },
}

#[derive(Debug)]
pub enum LoadError {
    Parse(ParseError),
    Edl(EdlError),
    Decode(DecodebinError),
    NoVideoSink,
    NoAudioCallback,
    StartNotSeekable,
    SpeedNotSeekable,
    Spawn(std::io::Error),
    #[cfg(feature = "vulkan-video")]
    DecoderProperty {
        property: &'static str,
        error: g2g_core::PropError,
    },
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LoadError::Parse(error) => write!(f, "parse error: {error}"),
            LoadError::Edl(error) => write!(f, "edl:// timeline: {error}"),
            LoadError::Decode(error) => write!(f, "no decoder for the image sequence: {error:?}"),
            LoadError::NoVideoSink => {
                write!(
                    f,
                    "the launch line needs {PLAYER_VIDEO_SINK} or {PLAYER_AUDIO_SINK}"
                )
            }
            LoadError::NoAudioCallback => {
                write!(f, "{PLAYER_AUDIO_SINK} requires Player::set_audio_callback")
            }
            LoadError::StartNotSeekable => {
                f.write_str("a start position was given, but the media cannot seek")
            }
            LoadError::SpeedNotSeekable => {
                f.write_str("the speed is not 1, but the media cannot seek")
            }
            LoadError::Spawn(error) => write!(f, "failed to spawn the playback thread: {error}"),
            #[cfg(feature = "vulkan-video")]
            LoadError::DecoderProperty { property, error } => write!(
                f,
                "vulkanvideodec on the player's device refused {property}: {error:?}"
            ),
        }
    }
}

impl std::error::Error for LoadError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeekError {
    NoMedia,
    NotSeekable,
    NoPosition,
    UnknownFrameRate,
}

impl fmt::Display for SeekError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SeekError::NoMedia => f.write_str("nothing is loaded"),
            SeekError::NotSeekable => f.write_str("the loaded media cannot seek"),
            SeekError::NoPosition => f.write_str("no frame has been shown yet"),
            SeekError::UnknownFrameRate => f.write_str("the video has no fixed frame rate"),
        }
    }
}

impl std::error::Error for SeekError {}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SpeedError {
    NotPositive(f64),
    Seek(SeekError),
}

impl fmt::Display for SpeedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotPositive(speed) => write!(f, "a speed is a number above 0, not {speed}"),
            Self::Seek(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for SpeedError {}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InvalidVolume(pub f64);

impl fmt::Display for InvalidVolume {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "a volume is a number of at least 0, not {}", self.0)
    }
}

impl std::error::Error for InvalidVolume {}

#[derive(Debug)]
pub enum SelectTrackError {
    NoMedia,
    Unsupported,
    Load(LoadError),
}

impl fmt::Display for SelectTrackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoMedia => f.write_str("nothing is loaded"),
            Self::Unsupported => f.write_str(
                "selection needs a seekable file with a selectable track or subtitle kind",
            ),
            Self::Load(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for SelectTrackError {}

type WakeupCallback = Arc<dyn Fn() + Send + Sync>;

#[derive(Default)]
struct EventQueue {
    pending: Mutex<VecDeque<Event>>,
    arrived: Condvar,
    wakeup: Mutex<Option<WakeupCallback>>,
}

impl fmt::Debug for EventQueue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EventQueue").finish_non_exhaustive()
    }
}

impl EventQueue {
    fn push(&self, event: Event) {
        self.pending
            .lock()
            .expect("event queue lock")
            .push_back(event);
        self.arrived.notify_all();
        let wakeup = self.wakeup.lock().expect("wakeup callback lock").clone();
        if let Some(wakeup) = wakeup {
            wakeup();
        }
    }

    fn wait(&self, timeout: Duration) -> Option<Event> {
        let pending = self.pending.lock().expect("event queue lock");
        let (mut pending, _) = self
            .arrived
            .wait_timeout_while(pending, timeout, |pending| pending.is_empty())
            .expect("event queue lock");
        pending.pop_front()
    }
}

fn fps_of(framerate_q16: u32) -> f64 {
    let (numerator, denominator) = framerate_q16_to_fraction(framerate_q16);
    f64::from(numerator) / f64::from(denominator)
}

#[derive(Debug, Default)]
struct TrackCatalog {
    entries: Arc<[Track]>,
    from_container: bool,
}

// mpv keeps its speed across loads
#[derive(Debug)]
struct Speed(Mutex<f64>);

const NORMAL_SPEED: f64 = 1.0;

impl Default for Speed {
    fn default() -> Self {
        Self(Mutex::new(NORMAL_SPEED))
    }
}

#[derive(Debug, Default)]
pub(crate) struct Shared {
    events: EventQueue,
    frames: FrameSlot,
    paused: AtomicBool,
    speed: Speed,
    audio_delay_ns: Arc<AtomicI64>,
    eof_reached: AtomicBool,
    framerate_q16: Mutex<Option<u32>>,
    demux_size: Mutex<Option<VideoSize>>,
    // stream time of the furthest frame that reached the video decoder
    demuxed_position_ns: Mutex<Option<u64>>,
    frame_drop_count: AtomicU64,
    delayed_frame_count: AtomicU64,
    estimated_vf_fps: Mutex<Option<f64>>,
    video_params: Mutex<Option<VideoSize>>,
    video_out_params: Mutex<Option<VideoSize>>,
    osd_dimensions: Mutex<Option<OsdDimensions>>,
    audio_params: Mutex<Option<AudioParams>>,
    audio_levels: Mutex<Option<AudioLevels>>,
    tracks: Mutex<TrackCatalog>,
    chapters: Mutex<Arc<[Chapter]>>,
    loops: Loops,
    hide_video: AtomicBool,
    // what time-pos shows from a seek request until its first frame is presented, as mpv's does
    seek_target: Mutex<Option<Duration>>,
    // set by a seek request, taken by the flush that seek sends through playervideosink
    seek_flush_pending: AtomicBool,
    // seek requests the run has not taken yet, frames of an earlier seek still arrive meanwhile
    untaken_seeks: Mutex<u64>,
    overlay: Mutex<Vec<OverlayRectangle>>,
    scaling: PictureScaling,
    subtitles: Mutex<Subtitles>,
    // the playlist goes on once the current entry ends
    entry_follows: AtomicBool,
    // the last value reported for each observed property
    observed: Mutex<Vec<PropertyChange>>,
}

impl Shared {
    fn report(&self, value: PropertyChange) {
        let mut observed = self.observed.lock().expect("observed properties lock");
        let Some(last) = observed
            .iter_mut()
            .find(|last| last.property() == value.property())
        else {
            return;
        };
        if *last == value {
            return;
        }
        *last = value.clone();
        drop(observed);
        self.events.push(Event::PropertyChange(value));
    }

    fn set_track_list(&self, tracks: Vec<Track>) {
        let tracks: Arc<[Track]> = tracks.into();
        *self.tracks.lock().expect("track list lock") = TrackCatalog {
            from_container: !tracks.is_empty(),
            entries: tracks.clone(),
        };
        self.report(PropertyChange::TrackList(tracks));
    }

    // A single-stream source or an explicit graph can describe the branches
    // reaching the player even when no container catalog was available.
    pub(crate) fn note_playing_caps(&self, caps: &Caps) {
        let kind = StreamType::of(caps);
        let mut tracks = self.tracks.lock().expect("track list lock");
        if tracks.from_container {
            return;
        }
        let existing = tracks.entries.iter().position(|entry| entry.kind == kind);
        if existing.is_some_and(|index| tracks.entries[index].caps == *caps) {
            return;
        }
        let mut next = tracks.entries.to_vec();
        match existing {
            Some(index) => next[index].caps = caps.clone(),
            None => next.push(Track {
                kind,
                index: 0,
                caps: caps.clone(),
                tags: TagList::new(),
                selected: true,
            }),
        }
        tracks.entries = next.into();
        let next = tracks.entries.clone();
        drop(tracks);
        self.report(PropertyChange::TrackList(next));
    }

    fn set_paused(&self, paused: bool, state: Option<&StateController>) {
        self.paused.store(paused, Ordering::SeqCst);
        if let Some(state) = state {
            if paused {
                state.set_state(PipelineState::Paused);
            } else if state.is_prerolled() {
                state.set_state(PipelineState::Playing);
            }
        }
        self.report(PropertyChange::Pause(paused));
    }

    fn speed(&self) -> f64 {
        *self.speed.0.lock().expect("speed lock")
    }

    fn set_speed(&self, speed: f64) {
        *self.speed.0.lock().expect("speed lock") = speed;
        self.report(PropertyChange::Speed(speed));
    }

    fn seek_at_speed(&self, position: Duration) -> Seek {
        Seek {
            rate: self.speed(),
            ..Seek::flush_to(nanoseconds(position))
        }
    }

    fn set_eof_reached(&self, reached: bool) {
        self.eof_reached.store(reached, Ordering::SeqCst);
        self.report(PropertyChange::EofReached(reached));
    }

    fn post_end(&self, status: &RunStatus, end: EndFile) {
        if status.take_end_report() {
            self.events.push(Event::EntryEnded {
                entry: status.entry,
                end: end.clone(),
            });
            self.events.push(Event::EndFile(end));
        }
    }

    fn reach_end(&self, state: &StateController) {
        self.set_paused(true, Some(state));
        self.set_eof_reached(true);
    }

    pub(crate) fn set_demux_size(&self, size: Option<VideoSize>) {
        *self.demux_size.lock().expect("demux size lock") = size;
        self.report(PropertyChange::DemuxSize(size));
    }

    pub(crate) fn set_demuxed_position(&self, stream_time_ns: Option<u64>) {
        *self
            .demuxed_position_ns
            .lock()
            .expect("demuxed position lock") = stream_time_ns;
    }

    fn demuxer_cache_duration(&self, progress: Option<&PipelineProgress>) -> Option<Duration> {
        let demuxed_ns = (*self
            .demuxed_position_ns
            .lock()
            .expect("demuxed position lock"))?;
        let played = self.time_pos(progress)?;
        Some(Duration::from_nanos(demuxed_ns).saturating_sub(played))
    }

    pub(crate) fn set_frame_drop_count(&self, count: u64) {
        self.frame_drop_count.store(count, Ordering::SeqCst);
        self.report(PropertyChange::FrameDropCount(count));
    }

    pub(crate) fn set_delayed_frame_count(&self, count: u64) {
        self.delayed_frame_count.store(count, Ordering::SeqCst);
        self.report(PropertyChange::DelayedFrameCount(count));
    }

    pub(crate) fn set_estimated_vf_fps(&self, fps: Option<f64>) {
        *self.estimated_vf_fps.lock().expect("estimated fps lock") = fps;
        self.report(PropertyChange::EstimatedVfFps(fps));
    }

    pub(crate) fn set_video_params(&self, size: Option<VideoSize>) {
        *self.video_params.lock().expect("video params lock") = size;
        self.report(PropertyChange::VideoParams(size));
    }

    pub(crate) fn set_framerate_q16(&self, framerate_q16: Option<u32>) {
        *self.framerate_q16.lock().expect("frame rate lock") = framerate_q16;
        self.report(PropertyChange::ContainerFps(framerate_q16.map(fps_of)));
    }

    pub(crate) fn set_video_out_params(&self, size: Option<VideoSize>) {
        *self.video_out_params.lock().expect("video out params lock") = size;
        self.report(PropertyChange::VideoOutParams(size));
    }

    pub(crate) fn set_osd_dimensions(&self, dimensions: OsdDimensions) {
        *self.osd_dimensions.lock().expect("osd dimensions lock") = Some(dimensions);
        self.report(PropertyChange::OsdDimensions(Some(dimensions)));
    }

    pub(crate) fn set_audio_params(&self, params: Option<AudioParams>) {
        *self.audio_params.lock().expect("audio params lock") = params;
        self.report(PropertyChange::AudioParams(params));
    }

    fn time_pos(&self, progress: Option<&PipelineProgress>) -> Option<Duration> {
        let seek_target = *self.seek_target.lock().expect("seek target lock");
        seek_target.or_else(|| {
            progress
                .and_then(PipelineProgress::position)
                .map(Duration::from_nanos)
        })
    }

    fn show_seek_target(&self, shown: Duration) {
        *self.seek_target.lock().expect("seek target lock") = Some(shown);
        self.seek_flush_pending.store(true, Ordering::SeqCst);
    }

    pub(crate) fn seek_landed(&self) {
        *self.seek_target.lock().expect("seek target lock") = None;
        self.seek_flush_pending.store(false, Ordering::SeqCst);
        *self.untaken_seeks.lock().expect("untaken seeks lock") = 0;
    }

    fn request_seek(
        &self,
        seeks: &tokio::sync::mpsc::UnboundedSender<Duration>,
        target: Duration,
        shown: Duration,
    ) -> Result<(), SeekError> {
        *self.untaken_seeks.lock().expect("untaken seeks lock") += 1;
        self.show_seek_target(shown);
        // the playback thread is gone once the file ended, nothing is loaded then
        seeks.send(target).map_err(|_| {
            self.seek_landed();
            SeekError::NoMedia
        })
    }

    fn has_untaken_seek(&self) -> bool {
        *self.untaken_seeks.lock().expect("untaken seeks lock") > 0
    }

    fn seek_taken(&self) {
        let mut untaken = self.untaken_seeks.lock().expect("untaken seeks lock");
        // seek_landed can clear the count while a request is still queued
        *untaken = untaken.saturating_sub(1);
    }

    // a frame of an earlier seek must not end the display of a later seek's target
    pub(crate) fn latest_seek_landed(&self) -> bool {
        let is_latest = !self.has_untaken_seek();
        if is_latest {
            self.seek_landed();
        }
        is_latest
    }

    pub(crate) fn take_seek_flush(&self) -> bool {
        self.seek_flush_pending.swap(false, Ordering::SeqCst)
    }

    // the time left to play at the current speed, None without a known duration
    fn remaining(&self, progress: &PipelineProgress) -> Option<Duration> {
        let duration = Duration::from_nanos(progress.duration()?);
        let left = duration.saturating_sub(self.time_pos(Some(progress))?);
        Duration::try_from_secs_f64(left.as_secs_f64() / self.speed()).ok()
    }

    fn report_progress(&self, progress: &PipelineProgress) {
        let position = self.time_pos(Some(progress));
        self.report(PropertyChange::TimePos(position));
        self.report(PropertyChange::Chapter(self.chapter_at(position)));
        self.report(PropertyChange::DemuxerCacheDuration(
            self.demuxer_cache_duration(Some(progress)),
        ));
        self.report(PropertyChange::Duration(
            progress.duration().map(Duration::from_nanos),
        ));
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlaybackStop {
    Active,
    Stop,
    Replace,
}

#[derive(Debug, Clone)]
struct SelectedFile {
    uri: String,
    selection: PlaybinTrackSelection,
    sound_output: AudioRoute,
    #[cfg(feature = "ffmpeg")]
    lowres: Lowres,
}

impl SelectedFile {
    fn sinks(&self) -> PlaybinSinks<'_> {
        PlaybinSinks {
            video: PLAYER_VIDEO_SINK,
            audio: self.sound_output.sink(),
        }
    }
}

struct OpenedMedia {
    graph: Graph<GraphNode>,
    selected_file: Option<SelectedFile>,
    tracks: Vec<Track>,
    sound_output: AudioRoute,
    needs_player_sink: bool,
    #[cfg(feature = "ffmpeg")]
    lowres: Lowres,
}

#[derive(Debug)]
struct Playback {
    state: StateController,
    progress: PipelineProgress,
    seek: Option<SeekController>,
    seeks: tokio::sync::mpsc::UnboundedSender<Duration>,
    stopping: Arc<Mutex<PlaybackStop>>,
    selected_file: Option<SelectedFile>,
    // where the run opened, its position until the first frame
    start: Duration,
    status: Arc<RunStatus>,
    reports: Arc<RunReports>,
    thread: JoinHandle<()>,
}

#[derive(Debug)]
struct PreparedRun {
    playback: Playback,
    tracks: Vec<Track>,
    shows_video: bool,
    // the thread waits for this before it runs the graph
    release: std::sync::mpsc::Sender<()>,
}

#[derive(Debug)]
struct InstalledRun {
    reports: Arc<RunReports>,
    release: std::sync::mpsc::Sender<()>,
}

impl InstalledRun {
    fn go(self) {
        self.reports.activate();
        // an entry opened ahead runs already
        let _ = self.release.send(());
    }
}

impl Playback {
    fn end(self, stop: PlaybackStop) {
        *self.stopping.lock().expect("playback stop lock") = stop;
        // g2g-core ends a run held open at the end of the stream only on shutdown
        if let Some(seek) = &self.seek {
            seek.shutdown();
        }
        self.state.set_state(PipelineState::Null);
        self.thread
            .join()
            .expect("the playback thread catches its own errors");
    }
}

fn unconnected_reports() -> Arc<RunReports> {
    RunReports::held(Arc::default())
}

#[derive(Debug)]
pub struct Player {
    core: Arc<PlayerCore>,
    playlist_worker: Option<PlaylistWorker>,
}

impl std::ops::Deref for Player {
    type Target = PlayerCore;

    fn deref(&self) -> &PlayerCore {
        &self.core
    }
}

// what the player shares with the thread that starts the next playlist entry
#[doc(hidden)]
#[derive(Debug)]
pub struct PlayerCore {
    registry: Registry,
    shared: Arc<Shared>,
    playback: Mutex<Option<Playback>>,
    // mpv keeps its vf chain across loads
    picture_filters: tokio::sync::watch::Sender<Vec<PictureFilter>>,
    controls: tokio::sync::watch::Sender<Controls>,
    sound_output: Mutex<AudioRoute>,
    #[cfg(feature = "ffmpeg")]
    lowres: Mutex<Lowres>,
    #[cfg(feature = "vulkan-video")]
    decode_device: Option<Arc<MultiCodecDecodeDevice>>,
    playlist: Mutex<Playlist>,
    // held while the entry that plays is replaced
    changing: Mutex<()>,
    // counts the settings an entry opened ahead was built with
    settings_generation: AtomicU64,
    wake_playlist: std::sync::mpsc::Sender<Wake>,
}

impl Default for Player {
    fn default() -> Self {
        Self::new()
    }
}

fn nanoseconds(position: Duration) -> u64 {
    u64::try_from(position.as_nanos()).unwrap_or(u64::MAX)
}

fn edl_sound_branch(quoted_uri: &str, stream: usize, sound_output: &AudioRoute) -> String {
    format!(
        "edlsrc uri={quoted_uri} stream={stream} media=audio ! audioconvert ! audioresample ! {}",
        sound_output.sink()
    )
}

fn edl_launch_line(uri: &str, sound_output: &AudioRoute) -> Result<String, LoadError> {
    // guikit's timelines carry their sound file in the stream after the first !new_stream
    const SOUND_STREAM: usize = 1;
    let edl = parse_edl_uri(uri).map_err(LoadError::Edl)?;
    let quoted = launch_quote(uri);
    let mut line = format!("edlsrc uri={quoted} ! {PLAYER_VIDEO_SINK}");
    if edl.streams.len() > SOUND_STREAM {
        line.push_str("  ");
        line.push_str(&edl_sound_branch(&quoted, SOUND_STREAM, sound_output));
    }
    Ok(line)
}

fn image_sequence_graph(
    registry: &Registry,
    sequence: ImageSequence<'_>,
    sound_output: &AudioRoute,
) -> Result<Graph<GraphNode>, LoadError> {
    let (numerator, denominator) = sequence.frames_per_second;
    let mut graph = match sequence.sound {
        Some(sound) => {
            let seconds =
                sequence.frames.len() as f64 * f64::from(denominator) / f64::from(numerator);
            let sound = sound.to_string_lossy();
            // edlsrc cuts the sound at the clip's length, so a longer file ends with the last frame
            let clip = format!("edl://%{}%{sound},0,{seconds}", sound.len());
            parse_launch(
                registry,
                &edl_sound_branch(&launch_quote(&clip), 0, sound_output),
            )
            .map_err(LoadError::Parse)?
        }
        None => Graph::new(),
    };
    let source =
        MultiFileSrc::from_files(sequence.frames.to_vec()).with_framerate(numerator, denominator);
    let caps = source
        .configured_output_caps()
        .expect("multifilesrc states its caps before negotiation");
    let source = graph.add_source(GraphNodeRef::Source(Box::new(source)));
    let sink = graph.add_sink(GraphNodeRef::Element(
        registry
            .make_element(PLAYER_VIDEO_SINK)
            .expect("Player registers its video sink"),
    ));
    let port = UriFanoutPort {
        stream_type: g2g_core::stream::StreamType::of(&caps),
        caps,
        has_clean_aperture: false,
    };
    registry
        .decodebin_port(
            &mut graph,
            source,
            sink,
            &port,
            &is_raw_video,
            PLAYBIN_MAX_DEPTH,
        )
        .map_err(LoadError::Decode)?;
    Ok(graph)
}

#[cfg(all(target_os = "linux", feature = "vulkan-video"))]
fn registry_with_gl_decoder(decodable: CapsSet) -> Registry {
    const DECODER: &str = "vulkanvideodec";
    let mut registry = default_registry();
    // the default entry takes every codec that any GPU of the machine decodes
    if registry.override_rank(DECODER, RankOverride::Excluded) {
        let mut templates = VulkanVideoDec::pad_templates();
        templates.retain(|template| template.direction == PadDirection::Source);
        templates.push(PadTemplate::sink(decodable));
        registry.register(
            ElementFactory::new(DECODER, templates, |_| Box::new(VulkanVideoDec::new()))
                .produces(MemoryDomainKind::VulkanTexture)
                .hardware(),
        );
    }
    registry
}

impl Player {
    pub fn new() -> Self {
        Self::with_video_sink(
            default_registry(),
            || Box::new(PlayerVideoSink::new(unconnected_reports(), SYSTEM_FRAMES)),
            #[cfg(feature = "vulkan-video")]
            None,
        )
    }

    #[cfg(feature = "vulkan-video")]
    pub fn with_gpu_decode() -> Result<(Self, GpuContext), VulkanVideoError> {
        let device = g2g_core::runtime::block_on(MultiCodecDecodeDevice::open())?;
        // wgpu textures bind only to the device that made them, so the host renders with this context
        let context = device.gpu_context();
        let player = Self::with_video_sink(
            default_registry(),
            || {
                Box::new(PlayerVideoSink::new(
                    unconnected_reports(),
                    GPU_OR_SYSTEM_FRAMES,
                ))
            },
            Some(Arc::new(device)),
        );
        Ok((player, context))
    }

    /// The player decodes on the GPU the current OpenGL context draws with, and
    /// [`GlRenderContext`] draws those pictures without a copy through system
    /// memory. Without such a decoder it logs a warning and decodes on the CPU.
    ///
    /// # Safety
    /// The GL context `get_proc_address` resolves entry points for must be current.
    #[cfg(all(target_os = "linux", feature = "vulkan-video"))]
    pub unsafe fn with_gl_decode(get_proc_address: impl Fn(&str) -> *const c_void) -> Self {
        // SAFETY: forwarded from the caller.
        let device = match unsafe { MultiCodecDecodeDevice::open_for_gl(get_proc_address) } {
            Ok(device) => device,
            Err(error) => {
                g2g_warn!(
                    Target::category("g2g-player"),
                    "video is decoded on the CPU: {error}"
                );
                return Self::new();
            }
        };
        Self::with_video_sink(
            registry_with_gl_decoder(device.input_caps()),
            || {
                Box::new(PlayerVideoSink::new(
                    unconnected_reports(),
                    GL_SHARED_OR_SYSTEM_FRAMES,
                ))
            },
            Some(Arc::new(device)),
        )
    }

    fn with_video_sink(
        mut registry: Registry,
        build: fn() -> Box<dyn DynAsyncElement>,
        #[cfg(feature = "vulkan-video")] decode_device: Option<Arc<MultiCodecDecodeDevice>>,
    ) -> Self {
        registry.register_launch(LaunchFactory::of::<PlayerVideoSink>(
            PLAYER_VIDEO_SINK,
            build,
        ));
        registry.register_launch(LaunchFactory::of::<PlayerAudioSink>(
            PLAYER_AUDIO_SINK,
            || Box::new(PlayerAudioSink::default()),
        ));
        let (wake_playlist, wakes) = std::sync::mpsc::channel();
        let core = Arc::new(PlayerCore {
            registry,
            shared: Arc::default(),
            playback: Mutex::new(None),
            picture_filters: tokio::sync::watch::Sender::new(Vec::new()),
            controls: tokio::sync::watch::Sender::new(Controls::default()),
            sound_output: Mutex::new(AudioRoute::BuiltIn(SoundOutput::default())),
            #[cfg(feature = "ffmpeg")]
            lowres: Mutex::new(Lowres::default()),
            #[cfg(feature = "vulkan-video")]
            decode_device,
            playlist: Mutex::default(),
            changing: Mutex::new(()),
            settings_generation: AtomicU64::new(0),
            wake_playlist,
        });
        Player {
            playlist_worker: Some(PlaylistWorker::spawn(core.clone(), wakes)),
            core,
        }
    }
}

impl PlayerCore {
    fn open_media(&self, media: Media<'_>) -> Result<OpenedMedia, LoadError> {
        let sound_output = self.sound_output.lock().expect("sound output lock").clone();
        #[cfg(feature = "ffmpeg")]
        let lowres = *self.lowres.lock().expect("lowres lock");
        if let Media::Uri(uri) = media {
            let file = SelectedFile {
                uri: uri.to_string(),
                selection: PlaybinTrackSelection::default(),
                sound_output: sound_output.clone(),
                #[cfg(feature = "ffmpeg")]
                lowres,
            };
            if let Some(FileTrackPlaybin { graph, tracks }) =
                file_track_playbin(&self.registry, &file.sinks(), uri, file.selection)
                    .map_err(LoadError::Parse)?
            {
                return Ok(OpenedMedia {
                    graph,
                    selected_file: Some(file),
                    tracks,
                    sound_output,
                    needs_player_sink: false,
                    #[cfg(feature = "ffmpeg")]
                    lowres,
                });
            }
        }
        let launch = |line: &str| parse_launch(&self.registry, line).map_err(LoadError::Parse);
        let graph = match media {
            Media::Uri(uri) if uri.starts_with("edl://") => {
                launch(&edl_launch_line(uri, &sound_output)?)?
            }
            Media::Uri(uri) => launch(&format!(
                "playbin uri={} video-sink={PLAYER_VIDEO_SINK} audio-sink={}",
                launch_quote(uri),
                sound_output.sink()
            ))?,
            Media::LaunchLine(line) => launch(line)?,
            Media::ImageSequence(sequence) => {
                image_sequence_graph(&self.registry, sequence, &sound_output)?
            }
        };
        Ok(OpenedMedia {
            graph,
            selected_file: None,
            tracks: Vec::new(),
            sound_output,
            needs_player_sink: matches!(media, Media::LaunchLine(_)),
            #[cfg(feature = "ffmpeg")]
            lowres,
        })
    }

    fn prepare_run(
        &self,
        opened: OpenedMedia,
        entry: EntryId,
        start: Option<Duration>,
        replacement_seek: Option<(SeekController, SeekTicket)>,
    ) -> Result<PreparedRun, LoadError> {
        let mut graph = opened.graph;
        #[cfg(feature = "ffmpeg")]
        let lowres = {
            set_lowres_on_decoders(&mut graph, opened.lowres);
            opened.lowres != Lowres::Full
        };
        #[cfg(not(feature = "ffmpeg"))]
        let lowres = false;
        #[cfg(feature = "vulkan-video")]
        if let Some(device) = &self.decode_device {
            decode_on_player_device(&mut graph, device)?;
        }
        // Audio and video start together only once every sink has prerolled.
        let state = StateController::new(PipelineState::Paused);
        let reports = RunReports::held(self.shared.clone());
        let (video_sinks, has_host_audio) =
            connect_player_sinks(&mut graph, &reports, &opened.sound_output, &state)?;
        if video_sinks.is_empty() && !has_host_audio && opened.needs_player_sink {
            return Err(LoadError::NoVideoSink);
        }
        let mut controls = self.controls.subscribe();
        let installed_controls = *controls.borrow_and_update();
        let controlled_nodes = ControlledNodes {
            sound: insert_audio_controls(
                &mut graph,
                installed_controls,
                self.shared.audio_delay_ns.clone(),
                &reports,
            ),
            subtitles: delay_embedded_subtitles(&mut graph, installed_controls),
        };
        let stream_ends = insert_end_probes(&mut graph);
        let (decoded_video, decoded) = tokio::sync::watch::channel(None);
        if let Some(&first_sink) = video_sinks.first() {
            insert_video_params_probe(&mut graph, first_sink, &reports, decoded_video);
            insert_demux_probe(&mut graph, first_sink, &reports);
        }
        let (seek, initial_seek) = if let Some((seek, ticket)) = replacement_seek {
            (Some(seek), Some(ticket))
        } else if start.is_none() && self.shared.speed() == NORMAL_SPEED {
            // a source that cannot seek still plays, seek() refuses it
            (attach_seek_controller(&mut graph).ok(), None)
        } else {
            let first_seek = self.shared.seek_at_speed(start.unwrap_or_default());
            let (seek, _ticket) = attach_seek(&mut graph, first_seek).map_err(|_| match start {
                Some(_) => LoadError::StartNotSeekable,
                None => LoadError::SpeedNotSeekable,
            })?;
            (Some(seek), None)
        };
        if let Some(seek) = &seek {
            seek.keep_run_open();
        }
        let progress = PipelineProgress::new();
        let (seeks, seek_requests) = tokio::sync::mpsc::unbounded_channel();
        let stopping = Arc::new(Mutex::new(PlaybackStop::Active));
        let status = Arc::new(RunStatus::new(entry, self.wake_playlist.clone()));
        let run = PlaybackRun {
            graph,
            state: state.clone(),
            progress: progress.clone(),
            seek: seek.clone(),
            initial_seek,
            start: start.unwrap_or_default(),
            seeks: seeks.clone(),
            seek_requests,
            stopping: stopping.clone(),
            shared: self.shared.clone(),
            reports: reports.clone(),
            status: status.clone(),
            stream_ends,
            picture_filters: self.picture_filters.subscribe(),
            decoded,
            source_size: lowres.then(|| reports.source_size()),
            controls: (controlled_nodes.sound || controlled_nodes.subtitles).then_some(controls),
            controlled_nodes,
            installed_controls,
            has_video_sink: !video_sinks.is_empty(),
        };
        let (release, released) = std::sync::mpsc::channel();
        let thread = std::thread::Builder::new()
            .name("g2g-player".into())
            .spawn(move || {
                if released.recv().is_ok() {
                    run.run();
                }
            })
            .map_err(LoadError::Spawn)?;
        Ok(PreparedRun {
            playback: Playback {
                state,
                progress,
                seek,
                seeks,
                stopping,
                selected_file: opened.selected_file,
                start: start.unwrap_or_default(),
                status,
                reports,
                thread,
            },
            tracks: opened.tracks,
            shows_video: !video_sinks.is_empty(),
            release,
        })
    }

    fn install_run(&self, run: PreparedRun, pause: Option<bool>) -> InstalledRun {
        self.shared.set_eof_reached(false);
        self.shared.set_framerate_q16(None);
        if let Some(pause) = pause {
            self.shared.set_paused(pause, None);
        }
        self.shared.seek_landed();
        self.shared
            .hide_video
            .store(!run.shows_video, Ordering::SeqCst);
        self.shared.set_track_list(run.tracks);
        self.shared.frames.request_redraw();
        let installed = InstalledRun {
            reports: run.playback.reports.clone(),
            release: run.release,
        };
        *self.playback.lock().expect("playback lock") = Some(run.playback);
        installed
    }

    fn start_entry(
        &self,
        opened: OpenedMedia,
        entry: EntryId,
        options: LoadOptions,
    ) -> Result<(), LoadError> {
        let run = self.prepare_run(opened, entry, options.start, None)?;
        self.install_entry(run, options.pause);
        Ok(())
    }

    fn install_entry(&self, run: PreparedRun, pause: Option<bool>) {
        let entry = run.playback.status.entry;
        let installed = self.install_run(run, pause);
        self.shared.events.push(Event::EntryStarted(entry));
        self.shared.events.push(Event::FileLoaded);
        installed.go();
    }

    fn stop_playback(&self) {
        let Some(playback) = self.playback.lock().expect("playback lock").take() else {
            return;
        };
        self.retire_playback(playback, PlaybackStop::Stop);
        self.forget_file();
    }

    fn forget_file(&self) {
        self.shared.set_track_list(Vec::new());
        self.shared.set_chapters(&[]);
        self.shared.set_ab_loop(None);
        // mpv drops the tracks of sub-add on every load
        self.shared
            .subtitles
            .lock()
            .expect("subtitles lock")
            .drop_files();
        self.shared.frames.request_redraw();
    }

    fn retire_playback(&self, playback: Playback, stop: PlaybackStop) {
        playback.end(stop);
        self.forget_playback_state();
    }

    fn forget_playback_state(&self) {
        self.shared.seek_landed();
        self.shared.set_demux_size(None);
        self.shared.set_demuxed_position(None);
        self.shared.set_frame_drop_count(0);
        self.shared.set_delayed_frame_count(0);
        self.shared.set_estimated_vf_fps(None);
        self.shared.set_video_params(None);
        self.shared.set_video_out_params(None);
        self.shared.set_framerate_q16(None);
        self.shared.set_audio_params(None);
        *self.shared.audio_levels.lock().expect("audio levels lock") = None;
    }

    fn is_playback_thread(&self) -> bool {
        let playback = self.playback.lock().expect("playback lock");
        playback
            .as_ref()
            .is_some_and(|playback| playback.thread.thread().id() == std::thread::current().id())
    }

    // the entry opened ahead was built with the settings before this change
    fn settings_changed(&self) {
        self.settings_generation.fetch_add(1, Ordering::SeqCst);
        self.wake_playlist(Wake::Check);
    }
}

impl Player {
    pub fn load(&self, media: Media<'_>, options: LoadOptions) -> Result<(), LoadError> {
        let _changing = self.changing.lock().expect("playlist change lock");
        self.clear_and_stop();
        let entry = self.hold_single_entry(media);
        let started = self
            .open_media(media)
            .and_then(|opened| self.start_entry(opened, entry, options));
        if started.is_err() {
            self.forget_entries();
        }
        self.playlist_changed();
        started
    }

    /// Replace the active audio, video or subtitle track of a local file.
    /// The selected decode graph opens at the current position and keeps the
    /// pause state. Indices are per kind, as reported by `Property::TrackList`.
    pub fn select_track(
        &self,
        kind: StreamType,
        choice: TrackChoice,
    ) -> Result<(), SelectTrackError> {
        if self.is_playback_thread() {
            return Err(SelectTrackError::Unsupported);
        }
        let _changing = self.changing.lock().expect("playlist change lock");
        let mut file = {
            let playback = self.playback.lock().expect("playback lock");
            let playback = playback.as_ref().ok_or(SelectTrackError::NoMedia)?;
            playback
                .selected_file
                .clone()
                .filter(|_| playback.seek.is_some())
                .ok_or(SelectTrackError::Unsupported)?
        };
        let selected = match kind {
            StreamType::Video => &mut file.selection.video,
            StreamType::Audio => &mut file.selection.audio,
            StreamType::Text => &mut file.selection.subtitle,
            _ => return Err(SelectTrackError::Unsupported),
        };
        if *selected == choice {
            return Ok(());
        }
        *selected = choice;
        let FileTrackPlaybin { mut graph, tracks } =
            file_track_playbin(&self.registry, &file.sinks(), &file.uri, file.selection)
                .map_err(|error| SelectTrackError::Load(LoadError::Parse(error)))?
                .ok_or(SelectTrackError::Unsupported)?;
        let (position, entry) = {
            let playback = self.playback.lock().expect("playback lock");
            let playing = playback.as_ref().ok_or(SelectTrackError::NoMedia)?;
            let position = self
                .shared
                .time_pos(Some(&playing.progress))
                .unwrap_or_default();
            (position, playing.status.entry)
        };
        let replacement_seek = attach_seek(&mut graph, self.shared.seek_at_speed(position))
            .map_err(|_| SelectTrackError::Unsupported)?;
        #[cfg(feature = "ffmpeg")]
        let lowres = file.lowres;
        let opened = OpenedMedia {
            graph,
            sound_output: file.sound_output.clone(),
            selected_file: Some(file),
            tracks,
            needs_player_sink: false,
            #[cfg(feature = "ffmpeg")]
            lowres,
        };
        let run = self
            .prepare_run(opened, entry, Some(position), Some(replacement_seek))
            .map_err(SelectTrackError::Load)?;
        let previous = self.playback.lock().expect("playback lock").take();
        self.retire_playback(
            previous.expect("held by the playlist change lock"),
            PlaybackStop::Replace,
        );
        let installed = self.install_run(run, None);
        self.shared.show_seek_target(position);
        installed.go();
        Ok(())
    }

    // mpv's stop, which clears the playlist too
    pub fn stop(&self) {
        let _changing = self.changing.lock().expect("playlist change lock");
        self.clear_and_stop();
        self.playlist_changed();
    }

    pub fn pause(&self) {
        self.set_paused(true);
    }

    pub fn play(&self) {
        self.set_paused(false);
    }

    fn set_paused(&self, paused: bool) {
        let playback = self.playback.lock().expect("playback lock");
        self.shared
            .set_paused(paused, playback.as_ref().map(|playback| &playback.state));
        drop(playback);
        self.wake_playlist(Wake::Check);
    }

    pub fn seek(&self, position: Duration) -> Result<(), SeekError> {
        self.seek_showing(position, position)
    }

    fn seek_showing(&self, target: Duration, shown: Duration) -> Result<(), SeekError> {
        let playback = self.playback.lock().expect("playback lock");
        let playback = playback.as_ref().ok_or(SeekError::NoMedia)?;
        if playback.seek.is_none() {
            return Err(SeekError::NotSeekable);
        }
        self.shared.request_seek(&playback.seeks, target, shown)
    }

    fn restart_position(&self) -> Result<Option<Duration>, SeekError> {
        let playback = self.playback.lock().expect("playback lock");
        let Some(playback) = playback.as_ref() else {
            return Ok(None);
        };
        if playback.seek.is_none() {
            return Err(SeekError::NotSeekable);
        }
        let position = self.shared.time_pos(Some(&playback.progress));
        Ok(Some(position.unwrap_or(playback.start)))
    }

    pub fn set_audio_delay_ns(&self, delay_ns: i64) -> Result<(), SeekError> {
        if delay_ns == self.shared.audio_delay_ns.load(Ordering::SeqCst) {
            return Ok(());
        }
        let position = self.restart_position()?;
        self.shared.audio_delay_ns.store(delay_ns, Ordering::SeqCst);
        self.settings_changed();
        self.shared.report(PropertyChange::AudioDelayNs(delay_ns));
        position.map_or(Ok(()), |position| self.seek(position))
    }

    /// Play faster or slower at the same pitch, 1.0 being normal. The change is a
    /// seek to the current position, and it stays set for later loads.
    pub fn set_speed(&self, speed: f64) -> Result<(), SpeedError> {
        if !(speed.is_finite() && speed > 0.0) {
            return Err(SpeedError::NotPositive(speed));
        }
        if speed == self.shared.speed() {
            return Ok(());
        }
        let position = self.restart_position().map_err(SpeedError::Seek)?;
        self.shared.set_speed(speed);
        self.settings_changed();
        match position {
            Some(position) => self.seek(position).map_err(SpeedError::Seek),
            None => Ok(()),
        }
    }

    /// Set the linear gain of the sound, 1.0 leaving it unchanged. It stays set
    /// for later loads, as the mute does.
    pub fn set_volume(&self, volume: f64) -> Result<(), InvalidVolume> {
        if !(volume.is_finite() && volume >= 0.0) {
            return Err(InvalidVolume(volume));
        }
        self.controls
            .send_modify(|controls| controls.volume = volume);
        self.settings_changed();
        self.shared.report(PropertyChange::Volume(volume));
        Ok(())
    }

    pub fn set_mute(&self, mute: bool) {
        self.controls.send_modify(|controls| controls.mute = mute);
        self.settings_changed();
        self.shared.report(PropertyChange::Mute(mute));
    }

    fn seek_from_position(
        &self,
        target_and_shown: impl FnOnce(Duration) -> (Duration, Duration),
    ) -> Result<(), SeekError> {
        let position = {
            let playback = self.playback.lock().expect("playback lock");
            let playback = playback.as_ref().ok_or(SeekError::NoMedia)?;
            self.shared
                .time_pos(Some(&playback.progress))
                .ok_or(SeekError::NoPosition)?
        };
        let (target, shown) = target_and_shown(position);
        self.seek_showing(target, shown)
    }

    pub fn seek_forward(&self, offset: Duration) -> Result<(), SeekError> {
        self.seek_from_position(|position| {
            let target = position.saturating_add(offset);
            (target, target)
        })
    }

    pub fn seek_backward(&self, offset: Duration) -> Result<(), SeekError> {
        self.seek_from_position(|position| {
            let target = position.saturating_sub(offset);
            (target, target)
        })
    }

    fn frame_period(&self) -> Result<Duration, SeekError> {
        let framerate_q16 = self
            .shared
            .framerate_q16
            .lock()
            .expect("frame rate lock")
            .ok_or(SeekError::UnknownFrameRate)?;
        let period =
            framerate_q16_period_ns(framerate_q16).expect("stored frame rates are never zero");
        Ok(Duration::from_nanos(period))
    }

    pub fn frame_step(&self) -> Result<(), SeekError> {
        let period = self.frame_period()?;
        self.pause();
        // seeks land on the first frame at or after the target
        self.seek_from_position(|position| {
            (
                position.saturating_add(period / 2),
                position.saturating_add(period),
            )
        })
    }

    pub fn frame_back_step(&self) -> Result<(), SeekError> {
        let period = self.frame_period()?;
        self.pause();
        self.seek_from_position(|position| {
            (
                position.saturating_sub(period + period / 2),
                position.saturating_sub(period),
            )
        })
    }

    pub fn property(&self, property: Property) -> PropertyChange {
        let playback = self.playback.lock().expect("playback lock");
        let progress = playback.as_ref().map(|playback| &playback.progress);
        match property {
            Property::Pause => PropertyChange::Pause(self.shared.paused.load(Ordering::SeqCst)),
            Property::TimePos => PropertyChange::TimePos(self.shared.time_pos(progress)),
            Property::Duration => PropertyChange::Duration(
                progress
                    .and_then(PipelineProgress::duration)
                    .map(Duration::from_nanos),
            ),
            Property::EofReached => {
                PropertyChange::EofReached(self.shared.eof_reached.load(Ordering::SeqCst))
            }
            Property::DemuxSize => {
                PropertyChange::DemuxSize(*self.shared.demux_size.lock().expect("demux size lock"))
            }
            Property::FrameDropCount => {
                PropertyChange::FrameDropCount(self.shared.frame_drop_count.load(Ordering::SeqCst))
            }
            Property::DelayedFrameCount => PropertyChange::DelayedFrameCount(
                self.shared.delayed_frame_count.load(Ordering::SeqCst),
            ),
            Property::EstimatedVfFps => PropertyChange::EstimatedVfFps(
                *self
                    .shared
                    .estimated_vf_fps
                    .lock()
                    .expect("estimated fps lock"),
            ),
            Property::DemuxerCacheDuration => {
                PropertyChange::DemuxerCacheDuration(self.shared.demuxer_cache_duration(progress))
            }
            Property::VideoParams => PropertyChange::VideoParams(
                *self.shared.video_params.lock().expect("video params lock"),
            ),
            Property::VideoOutParams => PropertyChange::VideoOutParams(
                *self
                    .shared
                    .video_out_params
                    .lock()
                    .expect("video out params lock"),
            ),
            Property::OsdDimensions => PropertyChange::OsdDimensions(
                *self
                    .shared
                    .osd_dimensions
                    .lock()
                    .expect("osd dimensions lock"),
            ),
            Property::AudioParams => PropertyChange::AudioParams(
                *self.shared.audio_params.lock().expect("audio params lock"),
            ),
            Property::ContainerFps => PropertyChange::ContainerFps(
                self.shared
                    .framerate_q16
                    .lock()
                    .expect("frame rate lock")
                    .map(fps_of),
            ),
            Property::TrackList => PropertyChange::TrackList(self.track_list()),
            Property::Speed => PropertyChange::Speed(self.shared.speed()),
            Property::Volume => PropertyChange::Volume(self.controls.borrow().volume),
            Property::Mute => PropertyChange::Mute(self.controls.borrow().mute),
            Property::Playlist => PropertyChange::Playlist(self.playlist()),
            Property::PlaylistPos => PropertyChange::PlaylistPos(self.playlist_position()),
            Property::LoopPlaylist => PropertyChange::LoopPlaylist(self.loops_playlist()),
            Property::ChapterList => PropertyChange::ChapterList(self.shared.chapters()),
            Property::LoopFile => PropertyChange::LoopFile(self.shared.loops.file()),
            Property::AbLoop => PropertyChange::AbLoop(self.shared.loops.ab()),
            Property::AudioDelayNs => {
                PropertyChange::AudioDelayNs(self.shared.audio_delay_ns.load(Ordering::SeqCst))
            }
            Property::ScaleMethod => PropertyChange::ScaleMethod(self.shared.scaling.method()),
            Property::Chapter => {
                PropertyChange::Chapter(self.shared.chapter_at(self.shared.time_pos(progress)))
            }
        }
    }

    pub fn observe(&self, property: Property) {
        let current = self.property(property);
        let mut observed = self
            .shared
            .observed
            .lock()
            .expect("observed properties lock");
        if observed.iter().any(|last| last.property() == property) {
            return;
        }
        observed.push(current.clone());
        drop(observed);
        self.shared.events.push(Event::PropertyChange(current));
    }

    pub fn wait_event(&self, timeout: Duration) -> Option<Event> {
        self.shared.events.wait(timeout)
    }

    /// Snapshot of the current file's tracks and their selection.
    pub fn track_list(&self) -> Arc<[Track]> {
        self.shared
            .tracks
            .lock()
            .expect("track list lock")
            .entries
            .clone()
    }

    pub fn set_update_callback(&self, update: impl Fn() + Send + Sync + 'static) {
        self.shared
            .frames
            .set_update_callback(Some(Arc::new(update)));
    }

    pub fn wants_redraw(&self) -> bool {
        self.shared.frames.wants_redraw()
    }

    pub fn set_overlay(&self, rectangles: Vec<OverlayRectangle>) {
        *self.shared.overlay.lock().expect("overlay lock") = rectangles;
        self.shared.frames.request_redraw();
    }

    pub fn set_subtitle_file(
        &self,
        slot: SubtitleSlot,
        path: Option<&std::path::Path>,
    ) -> std::io::Result<()> {
        let mut subtitles = self.shared.subtitles.lock().expect("subtitles lock");
        subtitles.load(slot, path)?;
        drop(subtitles);
        self.shared.frames.request_redraw();
        Ok(())
    }

    pub fn set_subtitle_visibility(&self, slot: SubtitleSlot, visible: bool) {
        let mut subtitles = self.shared.subtitles.lock().expect("subtitles lock");
        subtitles.set_visible(slot, visible);
        drop(subtitles);
        self.shared.frames.request_redraw();
    }

    pub fn set_subtitle_delay_ns(&self, slot: SubtitleSlot, delay_ns: i64) {
        let mut subtitles = self.shared.subtitles.lock().expect("subtitles lock");
        subtitles.set_delay_ns(slot, delay_ns);
        drop(subtitles);
        if slot == SubtitleSlot::Subtitle {
            self.controls
                .send_modify(|controls| controls.subtitle_delay_ns = delay_ns);
            self.settings_changed();
        }
        self.shared.frames.request_redraw();
    }

    pub fn set_video_filters(&self, filters: &[&str]) -> Result<(), VideoFilterError> {
        self.picture_filters.send_replace(parse_filters(filters)?);
        Ok(())
    }

    /// Select built-in sound output for the next load.
    pub fn set_sound_output(&self, output: SoundOutput) {
        *self.sound_output.lock().expect("sound output lock") = AudioRoute::BuiltIn(output);
        self.settings_changed();
    }

    /// Route sound from the next URI load to the host, or use `playeraudiosink`
    /// explicitly in a launch line. The playback thread calls `callback` with
    /// borrowed interleaved PCM at its presentation time and signals seek flushes
    /// and end of stream. Copy any samples that must outlive the call.
    /// Callbacks should return promptly and must not invoke `load`, `stop`,
    /// `select_track` or a playlist method on this player, since those operations
    /// join the thread.
    pub fn set_audio_callback(
        &self,
        callback: impl Fn(AudioOutputEvent<'_>) + Send + Sync + 'static,
    ) {
        *self.sound_output.lock().expect("sound output lock") =
            AudioRoute::Host(AudioCallback::new(callback));
        self.settings_changed();
    }

    // mpv's vd-lavc-o=lowres, takes effect at the next load
    #[cfg(feature = "ffmpeg")]
    pub fn set_lowres(&self, lowres: Lowres) {
        *self.lowres.lock().expect("lowres lock") = lowres;
        self.settings_changed();
    }

    pub fn set_level_meter(&self, window: Option<Duration>) {
        let mut levels = self.shared.audio_levels.lock().expect("audio levels lock");
        self.controls
            .send_modify(|controls| controls.level_window = window);
        self.settings_changed();
        if window.is_none() {
            *levels = None;
        }
    }

    pub fn audio_levels(&self) -> Option<AudioLevels> {
        self.shared
            .audio_levels
            .lock()
            .expect("audio levels lock")
            .clone()
    }

    pub fn set_wakeup_callback(&self, wakeup: impl Fn() + Send + Sync + 'static) {
        *self
            .shared
            .events
            .wakeup
            .lock()
            .expect("wakeup callback lock") = Some(Arc::new(wakeup));
    }
}

impl Drop for Player {
    fn drop(&mut self) {
        self.stop();
        self.wake_playlist(Wake::Quit);
        let worker = self.playlist_worker.take().expect("taken only here");
        worker.join();
    }
}

fn connect_player_sinks(
    graph: &mut Graph<GraphNode>,
    reports: &Arc<RunReports>,
    audio: &AudioRoute,
    state: &StateController,
) -> Result<(Vec<NodeId>, bool), LoadError> {
    let mut video = Vec::new();
    let mut has_host_audio = false;
    for index in 0..graph.node_count() {
        let node = NodeId(index as u32);
        let Some(GraphNodeRef::Element(sink)) = graph.element_mut(node) else {
            continue;
        };
        // Launch factories cannot reach an individual player's callbacks.
        if sink.metadata() == PLAYER_VIDEO_SINK_METADATA {
            *sink = Box::new(PlayerVideoSink::new(reports.clone(), sink.input_domains()));
            video.push(node);
        } else if sink.metadata() == PLAYER_AUDIO_SINK_METADATA {
            let AudioRoute::Host(callback) = audio else {
                return Err(LoadError::NoAudioCallback);
            };
            *sink = Box::new(PlayerAudioSink::new(
                callback.clone(),
                state.clone(),
                reports.clone(),
            ));
            has_host_audio = true;
        }
    }
    Ok((video, has_host_audio))
}

#[cfg(feature = "vulkan-video")]
fn decode_on_player_device(
    graph: &mut Graph<GraphNode>,
    device: &Arc<MultiCodecDecodeDevice>,
) -> Result<(), LoadError> {
    for index in 0..graph.node_count() {
        let Some(GraphNodeRef::Element(built)) = graph.element_mut(NodeId(index as u32)) else {
            continue;
        };
        if built.metadata() != VULKANVIDEODEC_METADATA {
            continue;
        }
        let mut on_device: Box<dyn DynAsyncElement> =
            Box::new(VulkanVideoDec::on_device(device.clone()));
        for spec in built.properties() {
            let Some(value) = built.get_property(spec.name) else {
                continue;
            };
            on_device.set_property(spec.name, value).map_err(|error| {
                LoadError::DecoderProperty {
                    property: spec.name,
                    error,
                }
            })?;
        }
        *built = on_device;
    }
    Ok(())
}

fn insert_video_params_probe(
    graph: &mut Graph<GraphNode>,
    sink: NodeId,
    reports: &Arc<RunReports>,
    decoded_video: tokio::sync::watch::Sender<Option<DecodedVideo>>,
) {
    let into_sink = graph
        .edges()
        .iter()
        .position(|edge| edge.dst.node == sink)
        .expect("parse_launch links every sink");
    let reports = reports.clone();
    let probe = CapsProbe::new(
        g2g_core::ElementMetadata::new(
            "Player video params probe",
            "Filter/Video",
            "Reports the decoded picture size to the g2g-player run",
            "Aaron Boxer <boxerab@protonmail.com>",
        ),
        move |caps, memory| {
            let Some(size) = video_size_of(caps) else {
                return;
            };
            let caps = caps.clone();
            reports.send(move |shared| {
                shared.set_video_params(Some(size));
                shared.note_playing_caps(&caps);
            });
            let decoded = DecodedVideo { size, memory };
            decoded_video.send_if_modified(|last| {
                let changed = *last != Some(decoded);
                *last = Some(decoded);
                changed
            });
        },
    );
    let probe = graph.insert_on_edge(into_sink, GraphNodeRef::element(probe));
    graph.set_node_name(probe, VIDEO_PARAMS_PROBE.to_string());
}

#[cfg(feature = "ffmpeg")]
fn set_lowres_on_decoders(graph: &mut Graph<GraphNode>, lowres: Lowres) {
    const LOWRES_PROPERTY: &str = "lowres";
    for index in 0..graph.node_count() {
        let Some(GraphNodeRef::Element(element)) = graph.element_mut(NodeId(index as u32)) else {
            continue;
        };
        if element
            .properties()
            .iter()
            .any(|spec| spec.name == LOWRES_PROPERTY)
        {
            element
                .set_property(
                    LOWRES_PROPERTY,
                    g2g_core::PropValue::Str(lowres.nick().into()),
                )
                .expect("lowres takes every Lowres nick");
        }
    }
}

fn is_video_decoder(graph: &Graph<GraphNode>, node: NodeId) -> bool {
    const VIDEO_DECODER_CLASSIFICATION: &str = "Codec/Decoder/Video";
    matches!(
        graph.element(node),
        Some(GraphNodeRef::Element(element))
            if element.metadata().classification.starts_with(VIDEO_DECODER_CLASSIFICATION)
    )
}

fn insert_demux_probe(graph: &mut Graph<GraphNode>, sink: NodeId, reports: &Arc<RunReports>) {
    let edge_into = |graph: &Graph<GraphNode>, node: NodeId| {
        graph.edges().iter().position(|edge| edge.dst.node == node)
    };
    let mut node = sink;
    let into_decoder = loop {
        let Some(edge) = edge_into(graph, node) else {
            return;
        };
        node = graph.edges()[edge].src.node;
        if is_video_decoder(graph, node) {
            break edge_into(graph, node).expect("decoders have an input");
        }
    };
    graph.insert_on_edge(
        into_decoder,
        GraphNodeRef::element(DemuxProbe::new(reports.clone())),
    );
}

struct PlaybackRun {
    graph: Graph<GraphNode>,
    state: StateController,
    progress: PipelineProgress,
    seek: Option<SeekController>,
    initial_seek: Option<SeekTicket>,
    // where the run opens
    start: Duration,
    seeks: tokio::sync::mpsc::UnboundedSender<Duration>,
    seek_requests: tokio::sync::mpsc::UnboundedReceiver<Duration>,
    stopping: Arc<Mutex<PlaybackStop>>,
    shared: Arc<Shared>,
    reports: Arc<RunReports>,
    status: Arc<RunStatus>,
    stream_ends: tokio::sync::watch::Receiver<StreamEnds>,
    picture_filters: tokio::sync::watch::Receiver<Vec<PictureFilter>>,
    decoded: tokio::sync::watch::Receiver<Option<DecodedVideo>>,
    source_size: Option<tokio::sync::watch::Receiver<Option<VideoSize>>>,
    // None when the graph has no audio sink and draws no subtitles
    controls: Option<tokio::sync::watch::Receiver<Controls>>,
    controlled_nodes: ControlledNodes,
    installed_controls: Controls,
    has_video_sink: bool,
}

async fn install_picture_filters(
    mutator: &GraphMutator<'_>,
    registry: &Registry,
    installed: Vec<String>,
    filters: Vec<PictureFilter>,
    decoded: Option<DecodedVideo>,
    source: Option<VideoSize>,
) -> Vec<String> {
    let target = Target::category("g2g-player");
    let mut remaining = installed;
    // GraphMutator::remove refuses an element whose removal hands the sink caps it does not accept
    while let Some(name) = remaining.pop() {
        if let Err(error) = mutator.remove(&name).await {
            g2g_error!(target, "cannot remove picture filter {name}: {error:?}");
            remaining.push(name);
            return remaining;
        }
    }
    let Some(decoded) = decoded.filter(|_| !filters.is_empty()) else {
        return Vec::new();
    };
    let elements = launch_chain(&filters, decoded.size, source).and_then(|chain| {
        // picture filters read system memory
        let chain = match decoded.memory {
            MemoryDomainKind::WgpuTexture => format!("wgpudownload ! {chain}"),
            MemoryDomainKind::VulkanTexture => format!("vulkandownload ! {chain}"),
            _ => chain,
        };
        parse_chain(registry, &chain)
            .map_err(|error| VideoFilterError::Malformed(error.to_string()))
    });
    let elements = match elements {
        Ok(elements) => elements,
        Err(error) => {
            g2g_error!(target, "{error}");
            return Vec::new();
        }
    };
    match mutator
        .insert_chain_after(VIDEO_PARAMS_PROBE, elements)
        .await
    {
        Ok(names) => names,
        Err(error) => {
            g2g_error!(target, "cannot insert the picture filters: {error:?}");
            Vec::new()
        }
    }
}

// None until the last frames have passed the decoders
fn ends_at(state: &StateController, end_ns: Option<u64>, reached: bool) -> Option<Instant> {
    match end_ns.zip(state.running_time_ns()) {
        Some((end_ns, now_ns)) => {
            Some(Instant::now() + Duration::from_nanos(end_ns.saturating_sub(now_ns)))
        }
        None => reached.then(Instant::now),
    }
}

fn seek_while_paused(
    state: &StateController,
    controller: &SeekController,
    seek: Seek,
) -> SeekTicket {
    // A flushing seek lets every sink accept a fresh frame while paused.
    state.set_state(PipelineState::Paused);
    state.request_repreroll();
    controller.seek(seek)
}

impl PlaybackRun {
    fn run(self) {
        let PlaybackRun {
            graph,
            state,
            progress,
            seek,
            initial_seek,
            start,
            seeks,
            mut seek_requests,
            stopping,
            shared,
            reports,
            status,
            mut stream_ends,
            mut picture_filters,
            mut decoded,
            mut source_size,
            mut controls,
            controlled_nodes,
            mut installed_controls,
            has_video_sink,
        } = self;
        #[cfg(windows)]
        let _timer = millisecond_timer::MillisecondTimer::start();
        let registry = default_registry();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .expect("build tokio runtime");
        let outcome = runtime.block_on(async {
            let clock = WallClock::new();
            let (bus, bus_handle) = Bus::new(PLAYER_BUS_CAPACITY);
            let mut builder = RunBuilder::new(graph, &clock, LINK_CAPACITY)
                .with_state(&state)
                .with_progress(&progress)
                .with_bus(&bus_handle);
            if let Some(seek) = &seek {
                builder = builder.with_seek_controller(seek);
            }
            let (mutator, run) = builder.run_mutable();
            let mutator = mutator.with_converters(g2g_plugins::registry::converters());
            tokio::pin!(run);
            let mut poll = tokio::time::interval(PROPERTY_POLL_INTERVAL);
            let mut awaiting_audio_resume = initial_seek.is_some() && !has_video_sink;
            let mut pending_seek = initial_seek;
            let mut installed_filters: Vec<String> = Vec::new();
            let mut pending_filters: Option<Pin<Box<dyn Future<Output = Vec<String>> + '_>>> = None;
            picture_filters.mark_changed();
            let mut filters_changed = false;
            let mut paused_filter_position = None;
            let mut pending_controls: Option<Pin<Box<dyn Future<Output = Controls> + '_>>> = None;
            let mut controls_changed = false;
            let mut declared_chapters: Vec<g2g_core::Chapter> = Vec::new();
            let mut span_start = start;
            loop {
                if controls_changed && pending_controls.is_none() {
                    controls_changed = false;
                    let wanted = *controls
                        .as_mut()
                        .expect("set only with controlled nodes")
                        .borrow_and_update();
                    pending_controls = Some(Box::pin(apply_controls(&mutator, controlled_nodes, installed_controls, wanted)));
                }
                let is_playing_entry = reports.active().is_some();
                // an entry opened ahead stays prerolled until its turn
                let paused = !is_playing_entry || shared.paused.load(Ordering::SeqCst);
                let end = stream_ends.borrow_and_update().running_time_ns();
                // a restart that plays nothing starts after the last frame, and would repeat without end
                let plays_anything = end.is_none_or(|end_ns| end_ns > 0);
                let restart = shared
                    .loops
                    .restart_at_end()
                    .filter(|_| seek.is_some() && plays_anything);
                let mut loop_jump = None;
                if is_playing_entry {
                    let settled = !paused && pending_seek.is_none() && !shared.has_untaken_seek();
                    let reached = seek.as_ref().is_some_and(SeekController::stream_ended);
                    let end_at = settled.then(|| ends_at(&state, end, reached)).flatten();
                    status.expect_end(end_at.filter(|_| restart.is_none()));
                    if settled {
                        let played = state.running_time_ns().map(|running_time_ns| PlayedSpan {
                            start: span_start,
                            running_time: Duration::from_nanos(running_time_ns),
                            speed: shared.speed(),
                        });
                        loop_jump = shared.loops.next_jump(played, end_at.zip(restart));
                    }
                }
                if let Some(jump) = loop_jump.filter(|jump| jump.at <= Instant::now()) {
                    shared
                        .request_seek(&seeks, jump.to, jump.to)
                        .expect("this run has the receiver");
                    loop_jump = None;
                }
                if filters_changed
                    && pending_filters.is_none()
                    && pending_seek.is_none()
                    && (!paused || seek.is_some())
                {
                    filters_changed = false;
                    let filters = picture_filters.borrow_and_update().clone();
                    let decoded_video = *decoded.borrow_and_update();
                    if !installed_filters.is_empty() || (decoded_video.is_some() && !filters.is_empty()) {
                        pending_filters = Some(Box::pin(install_picture_filters(
                            &mutator,
                            &registry,
                            core::mem::take(&mut installed_filters),
                            filters,
                            decoded_video,
                            source_size.as_mut().and_then(|size| *size.borrow_and_update()),
                        )));
                    }
                }
                if pending_filters.is_some()
                    && paused_filter_position.is_none()
                    && pending_seek.is_none()
                    && seek.is_some()
                    && paused
                    && state.state() == PipelineState::Paused
                {
                    if let Some(position) = progress.position() {
                        // Discard queued frames so a splice can send caps through a full link.
                        state.request_repreroll();
                        paused_filter_position = Some(Duration::from_nanos(position));
                    }
                }
                if pending_filters.is_none() {
                    if let Some((controller, position)) = seek.as_ref().zip(paused_filter_position) {
                        // A queued user seek will show the new filters at its requested position.
                        let user_seek = shared.seek_target.lock().expect("seek target lock");
                        if user_seek.is_none() {
                            paused_filter_position = None;
                            span_start = position;
                            pending_seek = Some(seek_while_paused(&state, controller, shared.seek_at_speed(position)));
                        }
                    }
                }
                tokio::select! {
                    outcome = &mut run => break outcome,
                    Ok(()) = async { controls.as_mut().expect("guarded by is_some").changed().await }, if controls.is_some() => {
                        controls_changed = true;
                    }
                    applied = async { pending_controls.as_mut().expect("guarded by is_some").await }, if pending_controls.is_some() => {
                        installed_controls = applied;
                        pending_controls = None;
                    }
                    _ = reports.activated(), if reports.is_held() => {}
                    Ok(()) = stream_ends.changed() => {}
                    () = async { tokio::time::sleep_until(loop_jump.expect("guarded by is_some").at.into()).await }, if loop_jump.is_some() => {}
                    Some(message) = bus.recv() => match message {
                        BusMessage::Level { element, peak_db, rms_db, .. } if is_playing_entry => {
                            let mut levels = shared.audio_levels.lock().expect("audio levels lock");
                            // readings posted before the meter was switched off still arrive after it
                            let metering = controls
                                .as_ref()
                                .is_some_and(|controls| controls.borrow().level_window.is_some());
                            if element == LEVEL_METER && metering {
                                *levels = Some(AudioLevels { peak_db, rms_db });
                            }
                        }
                        // mkvdemux posts only the chapters it has not posted before
                        BusMessage::Chapters(chapters) => {
                            declared_chapters.extend(chapters);
                            let declared = declared_chapters.clone();
                            reports.send(move |shared| shared.set_chapters(&declared));
                        }
                        _ => {}
                    },
                    Ok(()) = picture_filters.changed() => filters_changed = true,
                    Ok(()) = decoded.changed() => filters_changed = true,
                    Ok(()) = async { source_size.as_mut().expect("guarded by is_some").changed().await }, if source_size.is_some() => {
                        filters_changed = true;
                    }
                    installed = async { pending_filters.as_mut().expect("guarded by is_some").await }, if pending_filters.is_some() => {
                        installed_filters = installed;
                        pending_filters = None;
                    }
                    Some(position) = seek_requests.recv(), if paused_filter_position.is_none() || pending_filters.is_none() => {
                        let controller = seek.as_ref().expect("seek() refuses media that cannot seek");
                        paused_filter_position = None;
                        span_start = position;
                        awaiting_audio_resume = false;
                        pending_seek = Some(seek_while_paused(&state, controller, shared.seek_at_speed(position)));
                        shared.seek_taken();
                        shared.set_eof_reached(false);
                        shared.events.push(Event::Seek);
                    }
                    outcome = async { pending_seek.as_ref().expect("guarded by is_some").wait().await }, if pending_seek.is_some() => {
                        pending_seek = None;
                        if outcome == SeekOutcome::Served {
                            reports.send(|shared| shared.events.push(Event::PlaybackRestart));
                        }
                        // A replacement audio sink has no position until it prerolls.
                        if outcome != SeekOutcome::Served || (!has_video_sink && !awaiting_audio_resume) {
                            awaiting_audio_resume = false;
                            reports.send(|shared| {
                                shared.latest_seek_landed();
                            });
                        }
                    }
                    () = state.await_prerolled(), if state.state() == PipelineState::Paused && !paused => {
                        if !shared.paused.load(Ordering::SeqCst) {
                            state.set_state(PipelineState::Playing);
                        }
                    }
                    _ = poll.tick(), if is_playing_entry => {
                        if awaiting_audio_resume && pending_seek.is_none() && progress.position().is_some() {
                            awaiting_audio_resume = false;
                            shared.latest_seek_landed();
                        }
                        shared.report_progress(&progress);
                        if seek.is_some() && restart.is_none() && progress.position().is_some() {
                            status.expect_remaining(shared.remaining(&progress));
                        }
                        let parked_at_end = seek.as_ref().is_some_and(SeekController::stream_ended);
                        let follows = shared.entry_follows.load(Ordering::SeqCst);
                        if parked_at_end && !follows && restart.is_none() && paused_filter_position.is_none() && !shared.eof_reached.load(Ordering::SeqCst) {
                            shared.reach_end(&state);
                        }
                    }
                }
            }
        });
        if let Some(shared) = reports.active() {
            shared.report_progress(&progress);
        }
        let stopping = *stopping.lock().expect("playback stop lock");
        if stopping == PlaybackStop::Replace {
            return;
        }
        let end = match outcome {
            Ok(_) if stopping == PlaybackStop::Stop => EndFile::Stop,
            // a run with a muxer or a source that cannot seek ends at the end of the stream
            Ok(_) => {
                if !shared.entry_follows.load(Ordering::SeqCst) {
                    shared.reach_end(&state);
                }
                EndFile::Eof
            }
            Err(error) => EndFile::Error(RunFailure::Error(error).to_string()),
        };
        let posted = end.clone();
        let reported = status.clone();
        reports.send(move |shared| shared.post_end(&reported, posted));
        status.ended(end);
    }
}
