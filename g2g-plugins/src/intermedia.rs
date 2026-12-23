// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! The per-media in-process links, gst's `intervideosink` / `intervideosrc`,
//! `interaudiosink` / `interaudiosrc` and `intersubsink` / `intersubsrc`. Each
//! pair is joined by its `channel` name over the producer table of [`crate::inter`].
//! Unlike `intersrc`, these sources are live and never wait for a producer: they
//! send on their own clock, and fill in for a producer that is absent or late.

use core::fmt::Debug;
use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use g2g_core::frame::Frame;
use g2g_core::log::{short_type_name, Target};
use g2g_core::memory::{DomainSet, MemoryDomainKind};
use g2g_core::runtime::SourceLoop;
use g2g_core::time::{ns_to_ticks, ticks_to_ns};
use g2g_core::{
    g2g_error, AsyncElement, AudioFormat, Caps, CapsConstraint, CapsSet, ClockSync,
    ConfigureOutcome, ElementBound, ElementMetadata, FrameTiming, G2gError, LatencyReport,
    OutputSink, Pace, PadTemplate, PadTemplates, PipelinePacket, PresentationPacer, PropError,
    PropKind, PropValue, PropertySpec, Rate, RawVideoFormat, TextFormat, ANY_CHANNELS,
    ANY_SAMPLE_RATE, SYNC_PROPERTY,
};

use crate::audioconvert::{silence_byte, RAW_AUDIO_FORMATS};
use crate::fakemediasink::{raw_audio_caps, raw_video_caps};
use crate::fifobuffer::FifoBuffer;
use crate::inter::{producer_caps, subscribe, LinkKind, LinkName, Producer, CARRIED_DOMAIN};
use crate::livesource::{sleep_until, LivePacer};
use crate::numbuffers::{get_num_buffers, num_buffers_property, set_num_buffers};
use crate::videoconvert::{convert, FORMATS};
use crate::videosizeandrate::{VideoSizeAndRate, MAX_REQUESTED_FPS};
use crate::videotestsrc::raw_caps;

const DEFAULT_CHANNEL: &str = "default";
const CHANNEL_PROPERTY: PropertySpec = PropertySpec::new(
    "channel",
    PropKind::Str,
    "name that joins the sink and the sources of one link",
)
.with_default(DEFAULT_CHANNEL);
const NUM_BUFFERS_PROPERTY: PropertySpec =
    num_buffers_property("buffers to send before the end of the stream (-1 = no limit)");

static SINK_PROPS: &[PropertySpec] = &[CHANNEL_PROPERTY, SYNC_PROPERTY];

/// What a media kind adds to the shared sink and source: its caps, and what the
/// source sends on each tick of its clock.
pub trait InterMedia: Debug + Default + ElementBound + 'static {
    const DESCRIPTION: InterDescription;
    const SOURCE_PROPERTIES: &'static [PropertySpec];

    fn accepted_caps() -> CapsSet;
    // the caps the source can start with, given those of a producer that is already there
    fn produced_caps(producer: Option<&Caps>) -> CapsSet;
    fn output_caps(&self) -> Option<&Caps>;
    // takes the negotiated caps, or a producer's, whose framerate the source replaces with its own
    fn adopt_caps(&mut self, caps: &Caps) -> Result<(), G2gError>;
    fn receive(&mut self, frame: Frame) -> Result<(), G2gError>;
    // since the source started
    fn next_tick_ns(&self) -> u64;
    fn tick(&mut self, running_time_ns: u64) -> Result<Vec<PipelinePacket>, G2gError>;
    fn latency(&self) -> LatencyReport;
    fn set_property(&mut self, name: &str, value: &PropValue) -> Result<(), PropError>;
    fn get_property(&self, name: &str) -> Option<PropValue>;
}

#[derive(Debug, Clone, Copy)]
pub struct InterDescription {
    link: LinkKind,
    // consumer queue length: how much can arrive between two ticks
    queued_frames: usize,
    media: &'static str,
    sink: [&'static str; 3],
    source: [&'static str; 3],
}

fn link_name<M: InterMedia>(channel: &str) -> LinkName {
    LinkName {
        kind: M::DESCRIPTION.link,
        name: channel.to_string(),
    }
}

fn metadata([long_name, classification, description]: [&'static str; 3]) -> ElementMetadata {
    ElementMetadata::new(long_name, classification, description, crate::AARON_BOXER)
}

/// Hands each frame to the sources with the same `channel` at its presentation
/// time. One sink per channel at a time.
#[derive(Debug)]
pub struct InterMediaSink<M: InterMedia> {
    channel: String,
    producer: Producer,
    pacer: PresentationPacer,
    presented: u64,
    media: core::marker::PhantomData<M>,
}

pub type InterVideoSink = InterMediaSink<InterVideo>;
pub type InterAudioSink = InterMediaSink<InterAudio>;
pub type InterSubSink = InterMediaSink<InterSub>;

impl<M: InterMedia> Default for InterMediaSink<M> {
    fn default() -> Self {
        Self {
            channel: DEFAULT_CHANNEL.to_string(),
            producer: Producer::default(),
            pacer: PresentationPacer::new(),
            presented: 0,
            media: core::marker::PhantomData,
        }
    }
}

impl<M: InterMedia> InterMediaSink<M> {
    pub fn new() -> Self {
        Self::default()
    }

    // false for a frame outside the segment
    async fn wait_until_due(&mut self, timing: &FrameTiming) -> Result<bool, G2gError> {
        match (
            self.pacer.judge(timing, self.presented),
            self.pacer.clock_sync(),
        ) {
            (Pace::Drop, _) => return Ok(false),
            (Pace::Wait(ns), Some(sync)) => {
                sleep_until(sync, sync.now_ns().saturating_add(ns)).await?;
            }
            _ => {}
        }
        Ok(true)
    }
}

impl<M: InterMedia> AsyncElement for InterMediaSink<M> {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        if !M::accepted_caps().accepts(upstream_caps) {
            return Err(G2gError::CapsMismatch);
        }
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_sink(&self) -> CapsConstraint<'_> {
        CapsConstraint::Accepts(M::accepted_caps())
    }

    fn input_domains(&self) -> DomainSet {
        DomainSet::only(CARRIED_DOMAIN)
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.intercept_caps(absolute_caps)?;
        self.producer
            .announce(&link_name::<M>(&self.channel), absolute_caps)
            .inspect_err(|_| {
                g2g_error!(
                    Target::category(short_type_name::<Self>()),
                    "another {} sink is on channel `{}`",
                    M::DESCRIPTION.media,
                    self.channel
                );
            })?;
        Ok(ConfigureOutcome::Accepted)
    }

    fn set_clock_sync(&mut self, sync: ClockSync) {
        self.pacer.set_clock_sync(sync);
    }

    fn latency(&self) -> LatencyReport {
        self.pacer.latency()
    }

    fn metadata(&self) -> ElementMetadata {
        metadata(M::DESCRIPTION.sink)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        _out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    if self.wait_until_due(&frame.timing).await? {
                        self.presented += 1;
                        self.producer.publish(frame)?;
                    }
                }
                PipelinePacket::CapsChanged(caps) => {
                    self.producer
                        .announce(&link_name::<M>(&self.channel), &caps)?;
                }
                PipelinePacket::Segment(segment) => self.pacer.set_segment(segment),
                PipelinePacket::Flush => self.pacer.flush(),
                PipelinePacket::Eos => self.producer.end(),
                _ => {}
            }
            Ok(())
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        SINK_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "channel" => self.channel = value.as_str().ok_or(PropError::Type)?.to_string(),
            "sync" => self.pacer.set_sync(value.as_bool().ok_or(PropError::Type)?),
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "channel" => Some(PropValue::Str(self.channel.clone())),
            "sync" => self.pacer.get_property(name),
            _ => None,
        }
    }
}

impl<M: InterMedia> PadTemplates for InterMediaSink<M> {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([PadTemplate::sink(M::accepted_caps())])
    }
}

/// Sends what the sink with the same `channel` receives, on its own live clock.
#[derive(Debug)]
pub struct InterMediaSrc<M: InterMedia> {
    channel: String,
    num_buffers: u64,
    media: M,
    clock_sync: Option<ClockSync>,
}

pub type InterVideoSrc = InterMediaSrc<InterVideo>;
pub type InterAudioSrc = InterMediaSrc<InterAudio>;
pub type InterSubSrc = InterMediaSrc<InterSub>;

impl<M: InterMedia> Default for InterMediaSrc<M> {
    fn default() -> Self {
        Self {
            channel: DEFAULT_CHANNEL.to_string(),
            num_buffers: u64::MAX,
            media: M::default(),
            clock_sync: None,
        }
    }
}

impl<M: InterMedia> InterMediaSrc<M> {
    pub fn new() -> Self {
        Self::default()
    }

    fn produced_caps(&self) -> CapsSet {
        M::produced_caps(producer_caps(&link_name::<M>(&self.channel)).as_ref())
    }

    async fn send(&mut self, out: &mut dyn OutputSink) -> Result<u64, G2gError> {
        let sync = self.clock_sync.clone().ok_or(G2gError::NotConfigured)?;
        let mut announced = self
            .media
            .output_caps()
            .ok_or(G2gError::NotConfigured)?
            .clone();
        let link = link_name::<M>(&self.channel);
        let queued_frames = M::DESCRIPTION.queued_frames;
        let mut subscription = subscribe(&link, queued_frames);
        let mut pacer = LivePacer::new(sync);
        let mut sent = 0;
        while sent < self.num_buffers {
            let running_time_ns = pacer.wait_for(self.media.next_tick_ns()).await?;
            let ended = subscription.receiver.is_closed();
            while let Some(packet) = subscription.receiver.try_recv() {
                match packet {
                    PipelinePacket::CapsChanged(caps) => self.media.adopt_caps(&caps)?,
                    PipelinePacket::DataFrame(frame) => self.media.receive(frame)?,
                    _ => {}
                }
            }
            if ended {
                subscription = subscribe(&link, queued_frames);
            }
            let caps = self.media.output_caps().ok_or(G2gError::NotConfigured)?;
            if *caps != announced {
                announced = caps.clone();
                out.push(PipelinePacket::CapsChanged(caps.clone())).await?;
            }
            for mut packet in self.media.tick(running_time_ns)? {
                if let PipelinePacket::DataFrame(frame) = &mut packet {
                    frame.sequence = sent;
                    sent += 1;
                }
                out.push(packet).await?;
            }
        }
        out.push(PipelinePacket::Eos).await?;
        Ok(sent)
    }
}

impl<M: InterMedia> SourceLoop for InterMediaSrc<M> {
    type RunFuture<'a>
        = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>
    where
        Self: 'a;
    type CapsFuture<'a>
        = core::future::Ready<Result<Caps, G2gError>>
    where
        Self: 'a;

    fn intercept_caps<'a>(&'a mut self) -> Self::CapsFuture<'a> {
        let first = self.produced_caps().alternatives().first().cloned();
        core::future::ready(first.ok_or(G2gError::CapsMismatch))
    }

    async fn caps_constraint(&mut self) -> Result<CapsConstraint<'_>, G2gError> {
        Ok(CapsConstraint::Produces(self.produced_caps()))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.media.adopt_caps(absolute_caps)?;
        Ok(ConfigureOutcome::Accepted)
    }

    fn set_clock_sync(&mut self, sync: ClockSync) {
        self.clock_sync = Some(sync);
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(self.send(out))
    }

    fn latency(&self) -> LatencyReport {
        self.media.latency()
    }

    fn output_memory(&self) -> MemoryDomainKind {
        CARRIED_DOMAIN
    }

    fn metadata(&self) -> ElementMetadata {
        metadata(M::DESCRIPTION.source)
    }

    fn properties(&self) -> &'static [PropertySpec] {
        M::SOURCE_PROPERTIES
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "channel" => self.channel = value.as_str().ok_or(PropError::Type)?.to_string(),
            "num-buffers" => set_num_buffers(&mut self.num_buffers, &value)?,
            _ => self.media.set_property(name, &value)?,
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "channel" => Some(PropValue::Str(self.channel.clone())),
            "num-buffers" => Some(get_num_buffers(self.num_buffers)),
            _ => self.media.get_property(name),
        }
    }
}

impl<M: InterMedia> PadTemplates for InterMediaSrc<M> {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([PadTemplate::source(M::produced_caps(None))])
    }
}

fn live_timing(pts_ns: u64, duration_ns: u64) -> FrameTiming {
    #[cfg(feature = "std")]
    let arrival_ns = g2g_core::metrics::monotonic_ns();
    #[cfg(not(feature = "std"))]
    let arrival_ns = 0;
    FrameTiming {
        pts_ns,
        dts_ns: pts_ns,
        duration_ns,
        capture_ns: pts_ns,
        arrival_ns,
        keyframe: true,
        ..FrameTiming::default()
    }
}

// gst's defaults for an `intervideosrc` no caps filter constrains
const DEFAULT_VIDEO_FORMAT: RawVideoFormat = RawVideoFormat::I420;
const DEFAULT_SIZE_AND_RATE: VideoSizeAndRate = VideoSizeAndRate::new(320, 240, 30 << 16);
const DEFAULT_TIMEOUT_NS: u64 = 1_000_000_000;
const DEFAULT_TIMEOUT_TEXT: &str = "1000000000";

#[cfg(feature = "std")]
pub(crate) fn default_video_caps() -> Caps {
    raw_caps(
        DEFAULT_VIDEO_FORMAT,
        g2g_core::Dim::Fixed(DEFAULT_SIZE_AND_RATE.width()),
        g2g_core::Dim::Fixed(DEFAULT_SIZE_AND_RATE.height()),
        Rate::Fixed(DEFAULT_SIZE_AND_RATE.framerate_q16()),
    )
}

/// Raw video: the last picture repeated until `timeout` passes without a new one,
/// then black.
#[derive(Debug)]
pub struct InterVideo {
    timeout_ns: u64,
    caps: Option<Caps>,
    size_and_rate: VideoSizeAndRate,
    picture: Option<Frame>,
    ticks_since_new_picture: u64,
    black: Option<Frame>,
    ticks: u64,
}

impl Default for InterVideo {
    fn default() -> Self {
        Self {
            timeout_ns: DEFAULT_TIMEOUT_NS,
            caps: None,
            size_and_rate: DEFAULT_SIZE_AND_RATE,
            picture: None,
            ticks_since_new_picture: 0,
            black: None,
            ticks: 0,
        }
    }
}

impl InterVideo {
    fn ticks_ns(&self, ticks: u64) -> u64 {
        let ns = (u128::from(ticks) * 1_000_000_000) << 16;
        (ns / u128::from(self.size_and_rate.framerate_q16())) as u64
    }

    fn black_picture(&mut self) -> Result<Frame, G2gError> {
        const OPAQUE_BLACK_RGBA: [u8; 4] = [0, 0, 0, 0xFF];
        if let Some(black) = &self.black {
            return Ok(black.share());
        }
        let Some(Caps::RawVideo {
            format,
            colorimetry,
            ..
        }) = self.caps
        else {
            return Err(G2gError::NotConfigured);
        };
        let (width, height) = (
            self.size_and_rate.width() as usize,
            self.size_and_rate.height() as usize,
        );
        let rgba = OPAQUE_BLACK_RGBA.repeat(width * height);
        let pixels = convert(
            &rgba,
            RawVideoFormat::Rgba8,
            format,
            width,
            height,
            colorimetry,
        );
        let mut black = Frame::from_system_bytes(pixels.into_vec(), FrameTiming::default(), 0);
        black.domain.make_shareable();
        let shared = black.share();
        self.black = Some(black);
        Ok(shared)
    }
}

fn with_framerate(caps: &Caps, rate: Rate) -> Caps {
    let mut caps = caps.clone();
    if let Caps::RawVideo { framerate, .. } = &mut caps {
        *framerate = rate;
    }
    caps
}

static VIDEO_SOURCE_PROPS: &[PropertySpec] = &[
    CHANNEL_PROPERTY,
    NUM_BUFFERS_PROPERTY,
    PropertySpec::new(
        "timeout",
        PropKind::Uint,
        "nanoseconds without a new picture before the source sends black",
    )
    .with_default(DEFAULT_TIMEOUT_TEXT),
];

impl InterMedia for InterVideo {
    const DESCRIPTION: InterDescription = InterDescription {
        link: LinkKind::Video,
        // the newest picture is the only one a tick sends
        queued_frames: 2,
        media: "video",
        sink: [
            "Internal video sink",
            "Sink/Video",
            "Hands raw video to every intervideosrc on the same channel",
        ],
        source: [
            "Internal video source",
            "Source/Video",
            "Sends the video of the intervideosink on the same channel, black without one",
        ],
    };
    const SOURCE_PROPERTIES: &'static [PropertySpec] = VIDEO_SOURCE_PROPS;

    // the formats a black picture can be made in
    fn accepted_caps() -> CapsSet {
        let convertible = raw_video_caps()
            .alternatives()
            .iter()
            .filter(
                |caps| matches!(caps, Caps::RawVideo { format, .. } if FORMATS.contains(format)),
            )
            .cloned()
            .collect();
        CapsSet::from_alternatives(convertible)
    }

    fn produced_caps(producer: Option<&Caps>) -> CapsSet {
        let requested_framerate = Rate::Range {
            min_q16: 1,
            max_q16: MAX_REQUESTED_FPS << 16,
        };
        let Some(producer) = producer else {
            let mut formats = Vec::from([DEFAULT_VIDEO_FORMAT]);
            formats.extend(FORMATS.iter().filter(|f| **f != DEFAULT_VIDEO_FORMAT));
            return DEFAULT_SIZE_AND_RATE.produced_caps(
                &formats,
                requested_framerate,
                |format, width, height, framerate| Some(raw_caps(format, width, height, framerate)),
            );
        };
        let producer_framerate = match producer {
            Caps::RawVideo {
                framerate: fixed @ Rate::Fixed(1..),
                ..
            } => fixed.clone(),
            _ => Rate::Fixed(DEFAULT_SIZE_AND_RATE.framerate_q16()),
        };
        let offered =
            [producer_framerate, requested_framerate].map(|rate| with_framerate(producer, rate));
        CapsSet::from_alternatives(offered.to_vec())
    }

    fn output_caps(&self) -> Option<&Caps> {
        self.caps.as_ref()
    }

    fn adopt_caps(&mut self, caps: &Caps) -> Result<(), G2gError> {
        let caps = match &self.caps {
            Some(_) => with_framerate(caps, Rate::Fixed(self.size_and_rate.framerate_q16())),
            None => caps.clone(),
        };
        if self.caps.as_ref() == Some(&caps) {
            return Ok(());
        }
        self.size_and_rate.configure(&caps)?;
        self.picture = None;
        self.black = None;
        self.caps = Some(caps);
        Ok(())
    }

    fn receive(&mut self, mut frame: Frame) -> Result<(), G2gError> {
        frame.domain.make_shareable();
        self.picture = Some(frame);
        self.ticks_since_new_picture = 0;
        Ok(())
    }

    fn next_tick_ns(&self) -> u64 {
        self.ticks_ns(self.ticks)
    }

    fn tick(&mut self, running_time_ns: u64) -> Result<Vec<PipelinePacket>, G2gError> {
        if self.ticks_ns(self.ticks_since_new_picture) > self.timeout_ns {
            self.picture = None;
        }
        let mut frame = match &self.picture {
            Some(picture) => picture.share(),
            None => self.black_picture()?,
        };
        self.ticks_since_new_picture += 1;
        let duration_ns = self.ticks_ns(self.ticks + 1) - self.ticks_ns(self.ticks);
        self.ticks += 1;
        frame.timing = live_timing(running_time_ns, duration_ns);
        Ok(Vec::from([PipelinePacket::DataFrame(frame)]))
    }

    fn latency(&self) -> LatencyReport {
        LatencyReport::live(self.ticks_ns(1), None)
    }

    fn set_property(&mut self, name: &str, value: &PropValue) -> Result<(), PropError> {
        match name {
            "timeout" => self.timeout_ns = value.as_uint().ok_or(PropError::Type)?,
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        (name == "timeout").then_some(PropValue::Uint(self.timeout_ns))
    }
}

// gst's defaults for an `interaudiosrc` no caps filter constrains
const DEFAULT_AUDIO_FORMAT: AudioFormat = AudioFormat::PcmS16Le;
const DEFAULT_CHANNELS: u8 = 2;
const DEFAULT_SAMPLE_RATE: u32 = 48_000;
pub(crate) const DEFAULT_AUDIO_CAPS: Caps =
    pcm_caps(DEFAULT_AUDIO_FORMAT, DEFAULT_CHANNELS, DEFAULT_SAMPLE_RATE);

const fn pcm_caps(format: AudioFormat, channels: u8, sample_rate: u32) -> Caps {
    Caps::Audio {
        format,
        channels,
        sample_rate,
        channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
    }
}

const DEFAULT_BUFFER_TIME_NS: u64 = 1_000_000_000;
const DEFAULT_BUFFER_TIME_TEXT: &str = "1000000000";
const DEFAULT_LATENCY_TIME_NS: u64 = 100_000_000;
const DEFAULT_LATENCY_TIME_TEXT: &str = "100000000";
const DEFAULT_PERIOD_TIME_NS: u64 = 25_000_000;
const DEFAULT_PERIOD_TIME_TEXT: &str = "25000000";

#[derive(Debug, Clone, Copy)]
struct PcmLayout {
    format: AudioFormat,
    sample_rate: u32,
    bytes_per_sample_frame: usize,
}

/// PCM audio in buffers of `period-time`, silence ahead of the samples of a period
/// that is not full.
#[derive(Debug)]
pub struct InterAudio {
    buffer_time_ns: u64,
    latency_time_ns: u64,
    period_time_ns: u64,
    caps: Option<Caps>,
    layout: Option<PcmLayout>,
    samples: FifoBuffer<u8>,
    // the ticks before the last caps change, whose rate can differ
    earlier_ns: u64,
    sent_sample_frames: u64,
}

impl Default for InterAudio {
    fn default() -> Self {
        Self {
            buffer_time_ns: DEFAULT_BUFFER_TIME_NS,
            latency_time_ns: DEFAULT_LATENCY_TIME_NS,
            period_time_ns: DEFAULT_PERIOD_TIME_NS,
            caps: None,
            layout: None,
            samples: FifoBuffer::default(),
            earlier_ns: 0,
            sent_sample_frames: 0,
        }
    }
}

impl InterAudio {
    fn bytes_for(&self, layout: PcmLayout, duration_ns: u64) -> usize {
        ns_to_ticks(duration_ns, layout.sample_rate) as usize * layout.bytes_per_sample_frame
    }
}

static AUDIO_SOURCE_PROPS: &[PropertySpec] = &[
    CHANNEL_PROPERTY,
    NUM_BUFFERS_PROPERTY,
    PropertySpec::new(
        "buffer-time",
        PropKind::Uint,
        "nanoseconds of audio kept before the oldest is dropped",
    )
    .with_default(DEFAULT_BUFFER_TIME_TEXT),
    PropertySpec::new(
        "latency-time",
        PropKind::Uint,
        "minimum latency the source reports, in nanoseconds",
    )
    .with_default(DEFAULT_LATENCY_TIME_TEXT),
    PropertySpec::new(
        "period-time",
        PropKind::Uint,
        "nanoseconds of audio in each buffer",
    )
    .with_default(DEFAULT_PERIOD_TIME_TEXT),
];

impl InterMedia for InterAudio {
    const DESCRIPTION: InterDescription = InterDescription {
        link: LinkKind::Audio,
        // a second of audio in buffers of 4 ms
        queued_frames: 256,
        media: "audio",
        sink: [
            "Internal audio sink",
            "Sink/Audio",
            "Hands PCM audio to every interaudiosrc on the same channel",
        ],
        source: [
            "Internal audio source",
            "Source/Audio",
            "Sends the audio of the interaudiosink on the same channel, silence without one",
        ],
    };
    const SOURCE_PROPERTIES: &'static [PropertySpec] = AUDIO_SOURCE_PROPS;

    fn accepted_caps() -> CapsSet {
        raw_audio_caps()
    }

    fn produced_caps(producer: Option<&Caps>) -> CapsSet {
        if let Some(producer) = producer {
            return CapsSet::one(producer.clone());
        }
        // the default first, then what a caps filter can ask for in its place
        let mut alternatives = Vec::from([
            DEFAULT_AUDIO_CAPS,
            pcm_caps(DEFAULT_AUDIO_FORMAT, ANY_CHANNELS, DEFAULT_SAMPLE_RATE),
            pcm_caps(DEFAULT_AUDIO_FORMAT, DEFAULT_CHANNELS, ANY_SAMPLE_RATE),
        ]);
        for (channels, sample_rate) in [
            (DEFAULT_CHANNELS, DEFAULT_SAMPLE_RATE),
            (ANY_CHANNELS, DEFAULT_SAMPLE_RATE),
            (DEFAULT_CHANNELS, ANY_SAMPLE_RATE),
            (ANY_CHANNELS, ANY_SAMPLE_RATE),
        ] {
            alternatives
                .extend(RAW_AUDIO_FORMATS.map(|format| pcm_caps(format, channels, sample_rate)));
        }
        CapsSet::from_alternatives(alternatives)
    }

    fn output_caps(&self) -> Option<&Caps> {
        self.caps.as_ref()
    }

    fn adopt_caps(&mut self, caps: &Caps) -> Result<(), G2gError> {
        if self.caps.as_ref() == Some(caps) {
            return Ok(());
        }
        let Caps::Audio {
            format,
            channels,
            sample_rate,
            ..
        } = *caps
        else {
            return Err(G2gError::CapsMismatch);
        };
        let bytes_per_sample_frame = crate::waveformat::sample_frame_len(format, channels)
            .filter(|_| channels != ANY_CHANNELS && sample_rate != ANY_SAMPLE_RATE)
            .ok_or(G2gError::CapsMismatch)?;
        let one_sample_ns = ticks_to_ns(1, sample_rate).max(1);
        if self.period_time_ns < one_sample_ns || self.buffer_time_ns < self.period_time_ns {
            g2g_error!(
                Target::category("InterAudioSrc"),
                "period-time {} ns is shorter than a sample or longer than buffer-time {} ns",
                self.period_time_ns,
                self.buffer_time_ns
            );
            return Err(G2gError::CapsMismatch);
        }
        self.earlier_ns = self.next_tick_ns();
        self.sent_sample_frames = 0;
        self.samples.clear();
        self.layout = Some(PcmLayout {
            format,
            sample_rate,
            bytes_per_sample_frame,
        });
        self.caps = Some(caps.clone());
        Ok(())
    }

    fn receive(&mut self, frame: Frame) -> Result<(), G2gError> {
        let layout = self.layout.ok_or(G2gError::NotConfigured)?;
        self.samples
            .extend_from_slice(frame.domain.require_system_slice("interaudiosrc")?);
        let limit = self.bytes_for(layout, self.buffer_time_ns);
        let excess = self.samples.len().saturating_sub(limit);
        // whole periods at once, so a sink that runs fast costs one gap per period
        let period = self.bytes_for(layout, self.period_time_ns);
        self.samples.discard(excess.next_multiple_of(period));
        Ok(())
    }

    fn next_tick_ns(&self) -> u64 {
        let sent_ns = self.layout.map_or(0, |layout| {
            ticks_to_ns(self.sent_sample_frames, layout.sample_rate)
        });
        self.earlier_ns + sent_ns
    }

    fn tick(&mut self, running_time_ns: u64) -> Result<Vec<PipelinePacket>, G2gError> {
        let layout = self.layout.ok_or(G2gError::NotConfigured)?;
        let period = self.bytes_for(layout, self.period_time_ns);
        let available = self.samples.len().min(period);
        let available = available - available % layout.bytes_per_sample_frame;
        let mut bytes = alloc::vec![silence_byte(layout.format); period - available];
        bytes.extend(self.samples.take_front(available));
        let started_ns = self.next_tick_ns();
        self.sent_sample_frames += (period / layout.bytes_per_sample_frame) as u64;
        let timing = live_timing(running_time_ns, self.next_tick_ns() - started_ns);
        let frame = Frame::from_system_bytes(bytes, timing, 0);
        Ok(Vec::from([PipelinePacket::DataFrame(frame)]))
    }

    fn latency(&self) -> LatencyReport {
        LatencyReport::live(self.latency_time_ns, Some(self.buffer_time_ns))
    }

    fn set_property(&mut self, name: &str, value: &PropValue) -> Result<(), PropError> {
        let ns = value.as_uint().ok_or(PropError::Type)?;
        match name {
            "buffer-time" => self.buffer_time_ns = ns,
            "latency-time" => self.latency_time_ns = ns,
            "period-time" => self.period_time_ns = ns,
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        let ns = match name {
            "buffer-time" => self.buffer_time_ns,
            "latency-time" => self.latency_time_ns,
            "period-time" => self.period_time_ns,
            _ => return None,
        };
        Some(PropValue::Uint(ns))
    }
}

const CUE_TICK_NS: u64 = 20_000_000;

/// Text cues, each sent on the tick after it arrives. A tick without one is a gap,
/// so a muxer or an overlay does not wait for this stream.
#[derive(Debug, Default)]
pub struct InterSub {
    caps: Option<Caps>,
    cues: Vec<Frame>,
    ticks: u64,
}

static TEXT_SOURCE_PROPS: &[PropertySpec] = &[CHANNEL_PROPERTY, NUM_BUFFERS_PROPERTY];

fn text_caps() -> CapsSet {
    CapsSet::from_alternatives(
        [TextFormat::Utf8, TextFormat::PangoMarkup]
            .map(|format| Caps::Text { format })
            .to_vec(),
    )
}

impl InterMedia for InterSub {
    const DESCRIPTION: InterDescription = InterDescription {
        link: LinkKind::Text,
        queued_frames: 16,
        media: "subtitle",
        sink: [
            "Internal subtitle sink",
            "Sink/Subtitle",
            "Hands text cues to every intersubsrc on the same channel",
        ],
        source: [
            "Internal subtitle source",
            "Source/Subtitle",
            "Sends the text cues of the intersubsink on the same channel",
        ],
    };
    const SOURCE_PROPERTIES: &'static [PropertySpec] = TEXT_SOURCE_PROPS;

    fn accepted_caps() -> CapsSet {
        text_caps()
    }

    fn produced_caps(producer: Option<&Caps>) -> CapsSet {
        producer.map_or_else(text_caps, |producer| CapsSet::one(producer.clone()))
    }

    fn output_caps(&self) -> Option<&Caps> {
        self.caps.as_ref()
    }

    fn adopt_caps(&mut self, caps: &Caps) -> Result<(), G2gError> {
        if !text_caps().accepts(caps) {
            return Err(G2gError::CapsMismatch);
        }
        self.caps = Some(caps.clone());
        Ok(())
    }

    fn receive(&mut self, frame: Frame) -> Result<(), G2gError> {
        self.cues.push(frame);
        Ok(())
    }

    fn next_tick_ns(&self) -> u64 {
        self.ticks * CUE_TICK_NS
    }

    fn tick(&mut self, running_time_ns: u64) -> Result<Vec<PipelinePacket>, G2gError> {
        self.ticks += 1;
        if self.cues.is_empty() {
            return Ok(Vec::from([PipelinePacket::Gap {
                pts_ns: running_time_ns,
                duration_ns: CUE_TICK_NS,
            }]));
        }
        let cues = self.cues.drain(..).map(|mut cue| {
            cue.timing = live_timing(running_time_ns, cue.timing.duration_ns);
            PipelinePacket::DataFrame(cue)
        });
        Ok(cues.collect())
    }

    fn latency(&self) -> LatencyReport {
        LatencyReport::live(CUE_TICK_NS, None)
    }

    fn set_property(&mut self, _name: &str, _value: &PropValue) -> Result<(), PropError> {
        Err(PropError::Unknown)
    }

    fn get_property(&self, _name: &str) -> Option<PropValue> {
        None
    }
}
