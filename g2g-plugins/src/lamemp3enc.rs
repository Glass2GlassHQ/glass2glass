// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::string::ToString;
use alloc::vec::Vec;

use g2g_core::element::BoxFuture;
use g2g_core::frame::Frame;
use g2g_core::log::{short_type_name, Target};
use g2g_core::memory::{DomainSet, MemoryDomainKind};
use g2g_core::time::ticks_to_ns;
use g2g_core::{
    g2g_error, AsyncElement, AudioFormat, Caps, CapsConstraint, CapsSet, ChannelLayout,
    ConfigureOutcome, ElementMetadata, FrameTiming, G2gError, HardwareError, LatencyReport,
    OutputSink, PadTemplate, PadTemplates, PipelinePacket, PropError, PropKind, PropValue,
    PropertySpec, Segment, ANY_CHANNELS,
};

use crate::audioframe::{mp3_bitrates_kbps, mpa_header, MP3_DECODER_DELAY, MPA_HEADER_LEN};
use crate::audioinputspan::AudioInputSpan;
use crate::lame_ffi::{LameEncoder, LameSettings, RateControl, LIBMP3LAME};

const DEFAULT_BITRATE_KBPS: u32 = 128;
const MIN_BITRATE_KBPS: u32 = 8;
const MAX_BITRATE_KBPS: u32 = 320;
const DEFAULT_QUALITY: f32 = 4.0;
const MAX_QUALITY: f32 = 9.999;
// the most common rate first, which a source with an open rate takes
const SAMPLE_RATES: [u32; 9] = [
    44_100, 48_000, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025, 8_000,
];

/// The library `lamemp3enc` cannot run without, when this host lacks it.
pub fn missing_library() -> Option<&'static str> {
    (!crate::lame_ffi::is_installed()).then_some(LIBMP3LAME)
}

/// What the encoder holds steady: the sound quality or the bitrate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LameTarget {
    #[default]
    Quality,
    Bitrate,
}

impl LameTarget {
    const fn property_value(self) -> &'static str {
        match self {
            Self::Quality => "quality",
            Self::Bitrate => "bitrate",
        }
    }

    fn from_property_value(value: &str) -> Option<Self> {
        [Self::Quality, Self::Bitrate]
            .into_iter()
            .find(|target| target.property_value() == value)
    }
}

/// How much work LAME puts into each frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LameEngineQuality {
    Fast,
    #[default]
    Standard,
    High,
}

impl LameEngineQuality {
    const fn property_value(self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::Standard => "standard",
            Self::High => "high",
        }
    }

    fn from_property_value(value: &str) -> Option<Self> {
        [Self::Fast, Self::Standard, Self::High]
            .into_iter()
            .find(|quality| quality.property_value() == value)
    }

    // the values gst sets
    const fn algorithm_quality(self) -> Option<i32> {
        match self {
            Self::Fast => Some(7),
            Self::Standard => None,
            Self::High => Some(2),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PcmInput {
    channels: u8,
    sample_rate: u32,
}

impl PcmInput {
    fn from_caps(caps: &Caps) -> Option<Self> {
        match *caps {
            Caps::Audio {
                format: AudioFormat::PcmS16Le,
                channels: channels @ 1..=2,
                sample_rate,
                ..
            } if SAMPLE_RATES.contains(&sample_rate) => Some(Self {
                channels,
                sample_rate,
            }),
            _ => None,
        }
    }

    fn frame_bytes(&self) -> usize {
        usize::from(self.channels) * size_of::<i16>()
    }
}

fn mp3_caps(channels: u8, sample_rate: u32) -> Caps {
    Caps::Audio {
        format: AudioFormat::Mp3,
        channels,
        sample_rate,
        channel_layout: ChannelLayout::UNSPECIFIED,
    }
}

fn output_channels(mono: bool, input_channels: u8) -> u8 {
    if mono {
        1
    } else {
        input_channels
    }
}

// cuts the encoder's output into frames and times them by the samples they code
#[derive(Debug)]
struct Mp3Timeline {
    input: AudioInputSpan,
    encoder_delay: u32,
    coded_samples: u64,
    samples_per_frame: u64,
    // the start of a frame whose end the encoder still has
    partial_frame: Vec<u8>,
}

impl Mp3Timeline {
    fn new(sample_rate: u32, encoder_delay: u32, first_pts_ns: u64) -> Self {
        Self {
            input: AudioInputSpan::new(first_pts_ns, sample_rate),
            encoder_delay,
            coded_samples: 0,
            samples_per_frame: 0,
            partial_frame: Vec::new(),
        }
    }

    // the samples a decoder outputs ahead of the first input sample
    fn priming_ns(&self) -> u64 {
        ticks_to_ns(
            u64::from(self.encoder_delay) + MP3_DECODER_DELAY,
            self.input.sample_rate,
        )
    }

    fn pts_ns(&self) -> u64 {
        self.input.first_pts_ns + ticks_to_ns(self.coded_samples, self.input.sample_rate)
    }

    fn frames(&mut self, encoded: &[u8]) -> Result<Vec<(Vec<u8>, FrameTiming)>, G2gError> {
        self.partial_frame.extend_from_slice(encoded);
        let mut frames = Vec::new();
        while self.partial_frame.len() >= MPA_HEADER_LEN {
            let header =
                mpa_header(&self.partial_frame).ok_or(G2gError::Hardware(HardwareError::Other))?;
            if self.partial_frame.len() < header.frame_len {
                break;
            }
            let bytes = self.partial_frame.drain(..header.frame_len).collect();
            self.samples_per_frame = u64::from(header.samples_per_frame);
            let pts_ns = self.pts_ns();
            self.coded_samples += self.samples_per_frame;
            let timing = FrameTiming {
                pts_ns,
                dts_ns: pts_ns,
                // from one rounded time to the next, so the durations add up to the stream's length
                duration_ns: self.pts_ns() - pts_ns,
                keyframe: true,
                ..FrameTiming::default()
            };
            frames.push((bytes, timing));
        }
        Ok(frames)
    }

    // the last frames, without the samples LAME added behind the input
    fn last_frames(&mut self, encoded: &[u8]) -> Result<Vec<(Vec<u8>, FrameTiming)>, G2gError> {
        let mut frames = self.frames(encoded)?;
        let kept_until = u64::from(self.encoder_delay) + MP3_DECODER_DELAY + self.input.samples;
        while self.coded_samples >= kept_until + self.samples_per_frame && frames.len() > 1 {
            frames.pop();
            self.coded_samples -= self.samples_per_frame;
        }
        if let Some((_, timing)) = frames.last_mut() {
            let discarded = self
                .coded_samples
                .saturating_sub(kept_until)
                .min(self.samples_per_frame);
            timing.end_discard_ns = ticks_to_ns(discarded, self.input.sample_rate) as u32;
        }
        Ok(frames)
    }

    // presents the first input sample when `upstream` does, the priming ahead of it skipped
    fn presentation(&self, upstream: &Segment) -> Segment {
        let first_presented_ns = self.input.first_pts_ns.max(upstream.start);
        let priming_ns = self.priming_ns();
        let start = first_presented_ns + priming_ns;
        Segment {
            start,
            stop: upstream.stop.map(|stop| stop.saturating_add(priming_ns)),
            base: upstream
                .to_running_time(first_presented_ns)
                .unwrap_or(upstream.base),
            time: upstream
                .to_stream_time(first_presented_ns)
                .map_or(upstream.time, |time| time as i64),
            position: start,
            ..*upstream
        }
    }
}

#[derive(Debug)]
struct Mp3Stream {
    encoder: LameEncoder,
    timeline: Mp3Timeline,
}

/// Encodes S16LE PCM to MP3 with the system's libmp3lame.
///
/// # Example
///
/// ```no_run
/// use g2g_plugins::lamemp3enc::{LameMp3Enc, LameTarget};
///
/// let encoder = LameMp3Enc::new()
///     .with_target(LameTarget::Bitrate)
///     .with_cbr(true)
///     .with_bitrate_kbps(192);
/// ```
#[derive(Debug)]
pub struct LameMp3Enc {
    target: LameTarget,
    bitrate_kbps: u32,
    cbr: bool,
    quality: f32,
    engine_quality: LameEngineQuality,
    mono: bool,

    input: Option<PcmInput>,
    segment: Segment,
    stream: Option<Mp3Stream>,
    // bytes of a sample whose rest is in the next buffer
    partial_sample: Vec<u8>,
    caps_sent: bool,
    arrival_ns: u64,
    emitted: u64,
}

impl Default for LameMp3Enc {
    fn default() -> Self {
        Self::new()
    }
}

impl LameMp3Enc {
    pub fn new() -> Self {
        Self {
            target: LameTarget::default(),
            bitrate_kbps: DEFAULT_BITRATE_KBPS,
            cbr: false,
            quality: DEFAULT_QUALITY,
            engine_quality: LameEngineQuality::default(),
            mono: false,
            input: None,
            segment: Segment::new(),
            stream: None,
            partial_sample: Vec::new(),
            caps_sent: false,
            arrival_ns: 0,
            emitted: 0,
        }
    }

    pub fn with_target(mut self, target: LameTarget) -> Self {
        self.target = target;
        self
    }

    /// Set the bitrate of [`LameTarget::Bitrate`], in kbit/s.
    pub fn with_bitrate_kbps(mut self, kbps: u32) -> Self {
        self.bitrate_kbps = kbps;
        self
    }

    /// Code every frame at the bitrate, instead of reaching it on average.
    pub fn with_cbr(mut self, enabled: bool) -> Self {
        self.cbr = enabled;
        self
    }

    /// Count of MP3 frames pushed downstream.
    pub fn emitted(&self) -> u64 {
        self.emitted
    }

    fn rate_control(&self, sample_rate: u32) -> Result<RateControl, G2gError> {
        if self.target == LameTarget::Quality {
            return Ok(RateControl::Quality(self.quality));
        }
        let kbps = self.bitrate_kbps;
        let codable = mp3_bitrates_kbps(sample_rate).ok_or(G2gError::CapsMismatch)?;
        let (lowest, highest) = (codable[0], codable[codable.len() - 1]);
        let is_codable = if self.cbr {
            codable.contains(&kbps)
        } else {
            (lowest..=highest).contains(&kbps)
        };
        if !is_codable {
            g2g_error!(
                Target::category(short_type_name::<Self>()),
                "bitrate={kbps} is not an MP3 bitrate at {sample_rate} Hz: cbr=true takes one of {codable:?}, cbr=false takes {lowest} to {highest}"
            );
            return Err(G2gError::CapsMismatch);
        }
        Ok(if self.cbr {
            RateControl::ConstantKbps(kbps)
        } else {
            RateControl::AverageKbps(kbps)
        })
    }

    fn settings(&self, input: &PcmInput) -> Result<LameSettings, G2gError> {
        Ok(LameSettings {
            sample_rate: input.sample_rate,
            channels: input.channels,
            mono: self.mono,
            rate_control: self.rate_control(input.sample_rate)?,
            algorithm_quality: self.engine_quality.algorithm_quality(),
        })
    }

    async fn push_frames(
        &mut self,
        frames: Vec<(Vec<u8>, FrameTiming)>,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        for (bytes, timing) in frames {
            let timing = FrameTiming {
                arrival_ns: self.arrival_ns,
                ..timing
            };
            let frame = Frame::from_system_bytes(bytes, timing, self.emitted);
            self.emitted += 1;
            out.push(PipelinePacket::DataFrame(frame)).await?;
        }
        Ok(())
    }

    async fn start_stream(
        &mut self,
        first_pts_ns: u64,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let input = self.input.ok_or(G2gError::NotConfigured)?;
        let encoder = LameEncoder::new(&self.settings(&input)?)?;
        let timeline = Mp3Timeline::new(input.sample_rate, encoder.delay_samples(), first_pts_ns);
        if !self.caps_sent {
            let caps = mp3_caps(
                output_channels(self.mono, input.channels),
                input.sample_rate,
            );
            out.push(PipelinePacket::CapsChanged(caps)).await?;
            self.caps_sent = true;
        }
        let presentation = timeline.presentation(&self.segment);
        self.stream = Some(Mp3Stream { encoder, timeline });
        out.push(PipelinePacket::Segment(presentation)).await?;
        Ok(())
    }

    async fn encode(
        &mut self,
        pcm: &[u8],
        timing: &FrameTiming,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let input = self.input.ok_or(G2gError::NotConfigured)?;
        let gap = self
            .stream
            .as_ref()
            .is_some_and(|stream| stream.timeline.input.breaks_at(timing));
        if gap {
            self.finish_stream(out).await?;
        }
        self.partial_sample.extend_from_slice(pcm);
        let whole = self.partial_sample.len() / input.frame_bytes() * input.frame_bytes();
        if whole == 0 {
            return Ok(());
        }
        let samples: Vec<i16> = self
            .partial_sample
            .drain(..whole)
            .as_slice()
            .as_chunks::<{ size_of::<i16>() }>()
            .0
            .iter()
            .map(|bytes| i16::from_le_bytes([bytes[0], bytes[1]]))
            .collect();
        if self.stream.is_none() {
            self.start_stream(timing.pts_ns, out).await?;
        }
        let stream = self.stream.as_mut().ok_or(G2gError::NotConfigured)?;
        stream.timeline.input.samples += (samples.len() / usize::from(input.channels)) as u64;
        let encoded = stream.encoder.encode(&samples)?;
        let frames = stream.timeline.frames(&encoded)?;
        self.push_frames(frames, out).await
    }

    async fn finish_stream(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        let stream = self.stream.take();
        self.reset_timeline();
        let Some(Mp3Stream {
            encoder,
            mut timeline,
        }) = stream
        else {
            return Ok(());
        };
        let encoded = encoder.finish()?;
        let frames = timeline.last_frames(&encoded)?;
        self.push_frames(frames, out).await
    }
}

static LAME_MP3_ENC_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "target",
        PropKind::Str,
        "what the encoder holds steady: the sound quality or the bitrate",
    )
    .with_default("quality")
    .with_enum_values("quality | bitrate"),
    PropertySpec::new(
        "bitrate",
        PropKind::Int,
        "kbit/s for target=bitrate. With cbr=true one of 32 40 48 56 64 80 96 112 128 160 192 224 256 320 at 32 kHz and above, and of 8 16 24 32 40 48 56 64 80 96 112 128 144 160 below that, up to 64 at 12 kHz and below",
    )
    .with_default("128")
    .with_range("8", "320"),
    PropertySpec::new(
        "cbr",
        PropKind::Bool,
        "code every frame at bitrate instead of reaching it on average (target=bitrate only)",
    )
    .with_default("false"),
    PropertySpec::new(
        "quality",
        PropKind::Double,
        "variable bitrate quality for target=quality, 0 (best) to 9.999 (smallest)",
    )
    .with_default("4")
    .with_range("0", "9.999"),
    PropertySpec::new(
        "encoding-engine-quality",
        PropKind::Str,
        "how much work goes into each frame, at the same bitrate",
    )
    .with_default("standard")
    .with_enum_values("fast | standard | high"),
    PropertySpec::new("mono", PropKind::Bool, "mix stereo input to one channel")
        .with_default("false"),
];

impl AsyncElement for LameMp3Enc {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "LAME MP3 encoder",
            "Codec/Encoder/Audio",
            "Encodes S16LE PCM to MP3 with the system's libmp3lame",
            crate::AARON_BOXER,
        )
    }

    fn input_domains(&self) -> DomainSet {
        DomainSet::only(MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        PcmInput::from_caps(upstream_caps)
            .map(|_| upstream_caps.clone())
            .ok_or(G2gError::CapsMismatch)
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        let mono = self.mono;
        CapsConstraint::DerivedOutput(Box::new(move |input: &Caps| {
            let (channels, sample_rate) = match (input, PcmInput::from_caps(input)) {
                (_, Some(input)) => (input.channels, input.sample_rate),
                // a decoder ahead has not read its stream yet
                (
                    Caps::Audio {
                        format: AudioFormat::PcmS16Le,
                        channels: ANY_CHANNELS,
                        sample_rate,
                        ..
                    },
                    None,
                ) if SAMPLE_RATES.contains(sample_rate) => (ANY_CHANNELS, *sample_rate),
                _ => return CapsSet::from_alternatives(Vec::new()),
            };
            CapsSet::one(mp3_caps(output_channels(mono, channels), sample_rate))
        }))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        let input = PcmInput::from_caps(absolute_caps).ok_or(G2gError::CapsMismatch)?;
        self.rate_control(input.sample_rate)?;
        if let Some(library) = missing_library() {
            g2g_error!(
                Target::category(short_type_name::<Self>()),
                "{library} is not installed"
            );
            return Err(G2gError::Hardware(HardwareError::LibraryNotFound(library)));
        }
        if self.input != Some(input) {
            self.input = Some(input);
            self.caps_sent = false;
        }
        Ok(ConfigureOutcome::Accepted)
    }

    fn latency(&self) -> LatencyReport {
        const SAMPLES_PER_FRAME: u64 = 1152;
        let frame_ns = self
            .input
            .map_or(0, |input| ticks_to_ns(SAMPLES_PER_FRAME, input.sample_rate));
        LatencyReport {
            live: false,
            min_ns: frame_ns,
            max_ns: Some(frame_ns),
        }
    }

    fn finish_timeline<'a>(
        &'a mut self,
        out: &'a mut dyn OutputSink,
    ) -> Option<BoxFuture<'a, Result<(), G2gError>>> {
        Some(Box::pin(self.finish_stream(out)))
    }

    fn reset_timeline(&mut self) {
        self.stream = None;
        self.partial_sample.clear();
    }

    fn properties(&self) -> &'static [PropertySpec] {
        LAME_MP3_ENC_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "target" => {
                let value = value.as_str().ok_or(PropError::Type)?;
                self.target = LameTarget::from_property_value(value).ok_or(PropError::Value)?;
            }
            "bitrate" => {
                let kbps = value.as_int().ok_or(PropError::Type)?;
                self.bitrate_kbps = u32::try_from(kbps)
                    .ok()
                    .filter(|kbps| (MIN_BITRATE_KBPS..=MAX_BITRATE_KBPS).contains(kbps))
                    .ok_or(PropError::Value)?;
            }
            "cbr" => self.cbr = value.as_bool().ok_or(PropError::Type)?,
            "quality" => {
                let quality = value.as_double().ok_or(PropError::Type)? as f32;
                if !(0.0..=MAX_QUALITY).contains(&quality) {
                    return Err(PropError::Value);
                }
                self.quality = quality;
            }
            "encoding-engine-quality" => {
                let value = value.as_str().ok_or(PropError::Type)?;
                self.engine_quality =
                    LameEngineQuality::from_property_value(value).ok_or(PropError::Value)?;
            }
            "mono" => self.mono = value.as_bool().ok_or(PropError::Type)?,
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        Some(match name {
            "target" => PropValue::Str(self.target.property_value().to_string()),
            "bitrate" => PropValue::Int(i64::from(self.bitrate_kbps)),
            "cbr" => PropValue::Bool(self.cbr),
            "quality" => PropValue::Double(f64::from(self.quality)),
            "encoding-engine-quality" => {
                PropValue::Str(self.engine_quality.property_value().to_string())
            }
            "mono" => PropValue::Bool(self.mono),
            _ => return None,
        })
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    let pcm = frame
                        .domain
                        .require_system_slice(short_type_name::<Self>())?;
                    self.arrival_ns = frame.timing.arrival_ns;
                    self.encode(pcm, &frame.timing, out).await?;
                }
                PipelinePacket::Eos => self.finish_stream(out).await?,
                // goes out with the stream's priming added
                PipelinePacket::Segment(segment) => {
                    self.segment = segment;
                    if let Some(stream) = &self.stream {
                        let presentation = stream.timeline.presentation(&segment);
                        out.push(PipelinePacket::Segment(presentation)).await?;
                    }
                }
                gap @ PipelinePacket::Gap { .. } => {
                    self.finish_stream(out).await?;
                    out.push(gap).await?;
                }
                PipelinePacket::CapsChanged(_) => {}
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }
}

impl PadTemplates for LameMp3Enc {
    fn pad_templates() -> Vec<PadTemplate> {
        let input = SAMPLE_RATES
            .into_iter()
            .flat_map(|sample_rate| {
                [2, 1].map(|channels| Caps::Audio {
                    format: AudioFormat::PcmS16Le,
                    channels,
                    sample_rate,
                    channel_layout: ChannelLayout::UNSPECIFIED,
                })
            })
            .collect();
        let output = crate::typefind::elementary_audio_caps(AudioFormat::Mp3);
        Vec::from([
            PadTemplate::sink(CapsSet::from_alternatives(input)),
            PadTemplate::source(CapsSet::one(output)),
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audioframe::mp3_gapless;
    use crate::testutil::{data_bytes, CollectSink};
    use crate::xingmux::XingMux;

    const RATE: u32 = 44_100;
    const LAME_DELAY: u32 = 576;
    const SAMPLES_PER_FRAME: u64 = 1152;

    // tones LAME 4.0 coded at 48 kbit/s with no Xing frame, and the samples that went in
    const BARE_STREAMS: [(&[u8], u64); 2] = [
        (
            include_bytes!("../tests/fixtures/lame_bare_mono_44100_11000_samples.mp3"),
            11_000,
        ),
        // LAME's padding is longer than a frame here
        (
            include_bytes!("../tests/fixtures/lame_bare_mono_44100_10396_samples.mp3"),
            10_396,
        ),
    ];

    fn timed(
        encoded: &[u8],
        input_samples: u64,
        chunk_len: usize,
        first_pts_ns: u64,
    ) -> (Mp3Timeline, Vec<(Vec<u8>, FrameTiming)>) {
        let mut timeline = Mp3Timeline::new(RATE, LAME_DELAY, first_pts_ns);
        timeline.input.samples = input_samples;
        let (early, late) = encoded.split_at(encoded.len() / 2);
        let mut frames = Vec::new();
        for chunk in early.chunks(chunk_len) {
            frames.extend(timeline.frames(chunk).unwrap());
        }
        frames.extend(timeline.last_frames(late).unwrap());
        (timeline, frames)
    }

    #[test]
    fn frames_are_whole_and_their_times_join_up() {
        const FIRST_PTS_NS: u64 = 5_000_000;
        for (encoded, samples) in BARE_STREAMS {
            for chunk_len in [1, 100, 4096] {
                let (_, frames) = timed(encoded, samples, chunk_len, FIRST_PTS_NS);
                let mut next_pts_ns = FIRST_PTS_NS;
                let mut at = 0;
                for (bytes, timing) in &frames {
                    assert_eq!(mpa_header(bytes).unwrap().frame_len, bytes.len());
                    assert_eq!(&encoded[at..at + bytes.len()], &bytes[..]);
                    assert_eq!(timing.pts_ns, next_pts_ns);
                    at += bytes.len();
                    next_pts_ns += timing.duration_ns;
                }
                let decoded = frames.len() as u64 * SAMPLES_PER_FRAME;
                assert_eq!(next_pts_ns, FIRST_PTS_NS + ticks_to_ns(decoded, RATE));
            }
        }
    }

    #[test]
    fn output_that_is_not_mp3_is_an_error() {
        let mut timeline = Mp3Timeline::new(RATE, LAME_DELAY, 0);
        assert!(timeline.frames(b"RIFF....").is_err());
    }

    #[test]
    fn the_first_sample_presents_when_the_input_did() {
        const PRIMING: u64 = LAME_DELAY as u64 + MP3_DECODER_DELAY;
        let upstream = Segment {
            start: 1_000_000,
            base: 7_000_000,
            time: 1_000_000,
            stop: Some(90_000_000),
            ..Segment::new()
        };
        let priming_ns = ticks_to_ns(PRIMING, RATE);
        for (first_pts_ns, first_presented_ns) in [(3_000_000, 3_000_000), (0, 1_000_000)] {
            let segment = Mp3Timeline::new(RATE, LAME_DELAY, first_pts_ns).presentation(&upstream);
            assert_eq!(segment.start, first_presented_ns + priming_ns);
            assert_eq!(
                segment.to_running_time(segment.start),
                upstream.to_running_time(first_presented_ns)
            );
            assert_eq!(
                segment.to_stream_time(segment.start),
                upstream.to_stream_time(first_presented_ns)
            );
            assert_eq!(segment.stop, Some(90_000_000 + priming_ns));
        }
    }

    // what `lamemp3enc` sends for a stream whose first sample is at 0
    fn element_output(encoded: &[u8], samples: u64) -> Vec<PipelinePacket> {
        let (timeline, frames) = timed(encoded, samples, 100, 0);
        let segment = timeline.presentation(&Segment::new());
        let frames = frames.into_iter().map(|(bytes, timing)| {
            PipelinePacket::DataFrame(Frame::from_system_bytes(bytes, timing, 0))
        });
        [PipelinePacket::Segment(segment)]
            .into_iter()
            .chain(frames)
            .chain([PipelinePacket::Eos])
            .collect()
    }

    // `xingmux` writes the delay and padding that leave exactly the input's samples
    #[tokio::test]
    async fn xingmux_records_the_input_length() {
        for (encoded, samples) in BARE_STREAMS {
            let mut xingmux = XingMux::new();
            xingmux.configure_pipeline(&mp3_caps(1, RATE)).unwrap();
            let mut sink = CollectSink::default();
            for packet in element_output(encoded, samples) {
                xingmux.process(packet, &mut sink).await.unwrap();
            }
            let written = data_bytes(&sink.packets);
            let gapless = mp3_gapless(&written, &mpa_header(&written).unwrap()).unwrap();
            assert_eq!(gapless.encoder_delay, LAME_DELAY);
            let frames = u64::from(gapless.frames.unwrap());
            assert_eq!(
                frames * SAMPLES_PER_FRAME
                    - u64::from(gapless.encoder_delay)
                    - u64::from(gapless.padding),
                samples
            );
        }
    }

    #[cfg(feature = "mpeg-audio-decode")]
    async fn muxed(
        mut muxer: impl g2g_core::MultiInputElement,
        packets: Vec<PipelinePacket>,
    ) -> Vec<u8> {
        muxer.configure_pipeline(0, &mp3_caps(1, RATE)).unwrap();
        let mut sink = CollectSink::default();
        for packet in packets {
            muxer.process(0, packet, &mut sink).await.unwrap();
        }
        let mut file = Vec::new();
        for packet in &sink.packets {
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    file.extend_from_slice(frame.domain.as_system_slice().unwrap());
                }
                PipelinePacket::Overwrite { offset, frame } => {
                    let bytes = frame.domain.as_system_slice().unwrap();
                    file[*offset as usize..][..bytes.len()].copy_from_slice(bytes);
                }
                _ => {}
            }
        }
        file
    }

    // the largest difference from the 440 Hz tone the fixtures code
    #[cfg(feature = "mpeg-audio-decode")]
    fn largest_tone_error(pcm: &[u8]) -> f64 {
        const AMPLITUDE: f64 = 8_000.0;
        // the encoder and decoder both ramp at the edges
        const EDGE: usize = 1_200;
        let samples = pcm.len() / 2;
        (EDGE..samples - EDGE)
            .map(|index| {
                let turn = index as f64 / f64::from(RATE) * core::f64::consts::TAU;
                let decoded = i16::from_le_bytes([pcm[2 * index], pcm[2 * index + 1]]);
                ((turn * 440.0).sin() * AMPLITUDE - f64::from(decoded)).abs()
            })
            .fold(0.0, f64::max)
    }

    #[cfg(feature = "mpeg-audio-decode")]
    #[tokio::test]
    async fn each_file_format_decodes_to_the_input_samples() {
        use crate::{mkvmuxn::MkvMuxN, mp4muxn::Mp4MuxN};
        for (encoded, samples) in BARE_STREAMS {
            for (name, file, demuxer, extra_samples) in [
                (
                    "matroskamux",
                    muxed(MkvMuxN::new(1), element_output(encoded, samples)).await,
                    "matroskademux name=d d.audio_0",
                    0,
                ),
                (
                    "mp4mux",
                    muxed(Mp4MuxN::new(1), element_output(encoded, samples)).await,
                    "qtdemux name=d d.audio_0",
                    // an MP4 edit list counts whole milliseconds
                    RATE.div_ceil(1000),
                ),
            ] {
                let base = std::env::temp_dir().join(alloc::format!(
                    "g2g-lamemp3-{}-{name}-{samples}",
                    std::process::id()
                ));
                let (muxed_path, pcm_path) =
                    (base.with_extension("muxed"), base.with_extension("raw"));
                std::fs::write(&muxed_path, file).unwrap();
                let line = alloc::format!(
                    "filesrc location={} ! {demuxer} ! mpegaudiodec ! filesink location={}",
                    muxed_path.display(),
                    pcm_path.display()
                )
                .replace('\\', "/");
                let registry = crate::registry::default_registry();
                let graph = g2g_core::runtime::parse_launch(&registry, &line).unwrap();
                g2g_core::runtime::run_graph(graph, &g2g_core::MonotonicClock, 4)
                    .await
                    .unwrap();
                let pcm = std::fs::read(&pcm_path).unwrap();
                std::fs::remove_file(&muxed_path).unwrap();
                std::fs::remove_file(&pcm_path).unwrap();
                let decoded = pcm.len() as u64 / 2;
                let expected = samples..=samples + u64::from(extra_samples);
                assert!(
                    expected.contains(&decoded),
                    "{name}: {decoded} of {samples}"
                );
                let error = largest_tone_error(&pcm);
                // one sample early or late makes it 634
                assert!(error < 500.0, "{name} is off by {error}");
            }
        }
    }
}
