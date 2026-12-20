// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Speech-to-text on whisper.cpp (`whisper` feature, design/ml.md).
//!
//! `WhisperTranscribe` takes 16 kHz mono f32 PCM and emits one UTF-8
//! `Caps::Text` frame per transcribed segment, stamped with the segment's start
//! and length on the input timeline. Audio is gathered into windows of
//! `chunk-seconds` and each full window is transcribed in one call, so text
//! arrives one window late; what is left at EOS is transcribed then.
//! `word-timestamps` emits one frame per word. `commit=agreement` transcribes the
//! unconfirmed audio again every `chunk-seconds` and emits the words two passes
//! in a row agree on. Upstream
//! delivers the fixed format (`audioconvert format=F32LE channels=1 !
//! audioresample samplerate=16000` from anything else), the element does not
//! convert.

use core::future::Future;
use core::pin::Pin;

use whisper_rs::{
    DtwMode, DtwModelPreset, DtwParameters, FullParams, SamplingStrategy, WhisperContext,
    WhisperContextParameters, WhisperError, WhisperState,
};

use g2g_core::frame::Frame;
use g2g_core::memory::{DomainSet, MemoryDomainKind};
use g2g_core::{
    AsyncElement, AudioFormat, Caps, CapsConstraint, CapsSet, ChannelLayout, ConfigureOutcome,
    ElementMetadata, FrameTiming, G2gError, HardwareError, OutputSink, PadTemplate, PadTemplates,
    PipelinePacket, PropError, PropKind, PropValue, PropertySpec, TextFormat,
};

const LOG_CATEGORY: &str = "WhisperTranscribe";
/// Whisper models are trained on 16 kHz mono audio.
pub const SAMPLE_RATE: u32 = 16_000;
const CHANNELS: u8 = 1;
const BYTES_PER_SAMPLE: usize = core::mem::size_of::<f32>();
const DEFAULT_CHUNK_SECONDS: f64 = 10.0;
const DEFAULT_CHUNK_SECONDS_TEXT: &str = "10.0";
/// whisper.cpp rejects input shorter than one second, so a shorter tail is
/// padded with silence up to this.
const MIN_SAMPLES: usize = SAMPLE_RATE as usize;
const DEFAULT_LANGUAGE: &str = "en";
/// whisper.cpp's language name that turns on detection.
pub const AUTO_LANGUAGE: &str = "auto";
/// Segment timestamps come back in centiseconds.
const SEGMENT_TIMESTAMP_UNIT_NS: u64 = 10_000_000;
const NS_PER_SECOND: f64 = 1_000_000_000.0;
/// Greedy decoding keeps one candidate per step.
const GREEDY_BEST_OF: i32 = 1;
// whisper.cpp splits segments past this many characters, and with split_on_word
// only at word starts, so one character makes one segment per word
const ONE_WORD_SEGMENT_CHARACTERS: i32 = 1;
// whisper.cpp reads at most 30 seconds per call
const MAX_PASS_SAMPLES: usize = 30 * SAMPLE_RATE as usize;
// whisper reads the last emitted words again in the next pass, a little early, or
// as up to this many words starting within a second of the last one's end
const EMITTED_WORD_SLACK_NS: u64 = 100_000_000;
const REPEAT_SEARCH_WORDS: usize = 5;
const REPEAT_SEARCH_NS: u64 = 1_000_000_000;
// whisper_streaming's default: past this much audio, the agreement buffer drops
// what is before the last emitted sentence end
const AGREEMENT_TRIM_SAMPLES: usize = 15 * SAMPLE_RATE as usize;
const SENTENCE_ENDS: &[char] = &['.', '?', '!'];
// whisper.cpp's -dtw names and the alignment heads each model size uses
const DTW_PRESETS: &[(&str, DtwModelPreset)] = &[
    ("tiny", DtwModelPreset::Tiny),
    ("tiny.en", DtwModelPreset::TinyEn),
    ("base", DtwModelPreset::Base),
    ("base.en", DtwModelPreset::BaseEn),
    ("small", DtwModelPreset::Small),
    ("small.en", DtwModelPreset::SmallEn),
    ("medium", DtwModelPreset::Medium),
    ("medium.en", DtwModelPreset::MediumEn),
    ("large.v1", DtwModelPreset::LargeV1),
    ("large.v2", DtwModelPreset::LargeV2),
    ("large.v3", DtwModelPreset::LargeV3),
    ("large.v3.turbo", DtwModelPreset::LargeV3Turbo),
];
const NO_DTW: &str = "none";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WhisperCommit {
    Window,
    Agreement,
}

impl WhisperCommit {
    fn from_nick(nick: &str) -> Option<Self> {
        match nick {
            "window" => Some(Self::Window),
            "agreement" => Some(Self::Agreement),
            _ => None,
        }
    }

    fn nick(self) -> &'static str {
        match self {
            Self::Window => "window",
            Self::Agreement => "agreement",
        }
    }
}

/// A transcribed segment on the input timeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segment {
    pub text: String,
    pub pts_ns: u64,
    pub duration_ns: u64,
}

impl Segment {
    fn end_ns(&self) -> u64 {
        self.pts_ns.saturating_add(self.duration_ns)
    }

    // the word as two passes compare it, without case or surrounding punctuation
    fn spoken(&self) -> String {
        self.text
            .trim_matches(|character: char| !character.is_alphanumeric())
            .to_lowercase()
    }
}

fn same_words(a: &[Segment], b: &[Segment]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.spoken() == b.spoken())
}

struct LoadedWhisper {
    context: WhisperContext,
    state: WhisperState,
}

// the whisper handles have no `Debug` impl
impl core::fmt::Debug for LoadedWhisper {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("LoadedWhisper")
            .finish_non_exhaustive()
    }
}

/// Transcribes 16 kHz mono f32 audio into timed text frames.
///
/// # Example
///
/// ```no_run
/// use g2g_ml::whispertranscribe::WhisperTranscribe;
///
/// // gst-launch style: whispertranscribe model=ggml-tiny.en.bin chunk-seconds=5.0
/// let element = WhisperTranscribe::from_file("ggml-tiny.en.bin")
///     .unwrap()
///     .with_chunk_seconds(5.0);
/// ```
#[derive(Debug)]
pub struct WhisperTranscribe {
    model_path: Option<String>,
    language: String,
    translate: bool,
    chunk_seconds: f64,
    word_timestamps: bool,
    commit: WhisperCommit,
    dtw_preset: String,
    threads: u32,
    #[cfg(any(feature = "whisper-cuda", feature = "whisper-vulkan"))]
    use_gpu: bool,
    /// Index among the GPU devices ggml lists.
    #[cfg(any(feature = "whisper-cuda", feature = "whisper-vulkan"))]
    gpu_device: i32,
    model: Option<LoadedWhisper>,
    pcm: Vec<f32>,
    /// Input-timeline time of `pcm[0]`.
    chunk_start_ns: u64,
    samples_since_pass: usize,
    unconfirmed_words: Vec<Segment>,
    /// The last few emitted words, oldest first.
    emitted_words: Vec<Segment>,
    /// Input-timeline end of the last emitted sentence.
    sentence_end_ns: Option<u64>,
    sequence: u64,
    caps_emitted: bool,
    configured: bool,
}

impl Default for WhisperTranscribe {
    fn default() -> Self {
        Self::new()
    }
}

impl WhisperTranscribe {
    /// A model-less element; `model=` (or [`Self::from_file`]) loads one.
    pub fn new() -> Self {
        #[cfg(any(feature = "whisper-cuda", feature = "whisper-vulkan"))]
        let gpu_defaults = WhisperContextParameters::default();
        Self {
            model_path: None,
            language: String::from(DEFAULT_LANGUAGE),
            translate: false,
            chunk_seconds: DEFAULT_CHUNK_SECONDS,
            word_timestamps: false,
            commit: WhisperCommit::Window,
            dtw_preset: String::from(NO_DTW),
            threads: 0,
            #[cfg(any(feature = "whisper-cuda", feature = "whisper-vulkan"))]
            use_gpu: gpu_defaults.use_gpu,
            #[cfg(any(feature = "whisper-cuda", feature = "whisper-vulkan"))]
            gpu_device: gpu_defaults.gpu_device,
            model: None,
            pcm: Vec::new(),
            chunk_start_ns: 0,
            samples_since_pass: 0,
            unconfirmed_words: Vec::new(),
            emitted_words: Vec::new(),
            sentence_end_ns: None,
            sequence: 0,
            caps_emitted: false,
            configured: false,
        }
    }

    /// Load a ggml whisper model (`ggml-*.bin`).
    pub fn from_file(path: &str) -> Result<Self, G2gError> {
        let mut element = Self::new();
        element.load_model(path)?;
        Ok(element)
    }

    /// The spoken language as whisper names it (`en`, `de`, ...), or
    /// [`AUTO_LANGUAGE`] to detect it per window (the `language` property).
    pub fn with_language(mut self, language: &str) -> Self {
        self.language = String::from(language);
        self
    }

    /// Translate the speech to English instead of transcribing it (the
    /// `translate` property).
    pub fn with_translate(mut self, translate: bool) -> Self {
        self.translate = translate;
        self
    }

    /// How much audio each transcription call covers (the `chunk-seconds`
    /// property).
    pub fn with_chunk_seconds(mut self, seconds: f64) -> Self {
        self.chunk_seconds = seconds;
        self
    }

    pub fn with_word_timestamps(mut self, words: bool) -> Self {
        self.word_timestamps = words;
        self
    }

    pub fn with_commit(mut self, commit: WhisperCommit) -> Self {
        self.commit = commit;
        self
    }

    /// Decoder threads, `0` for whisper.cpp's default (the `threads` property).
    pub fn with_threads(mut self, threads: u32) -> Self {
        self.threads = threads;
        self
    }

    fn dtw_mode(&self) -> DtwMode<'static> {
        DTW_PRESETS
            .iter()
            .find(|(nick, _)| *nick == self.dtw_preset)
            .map_or(DtwMode::None, |(_, preset)| DtwMode::ModelPreset {
                model_preset: preset.clone(),
            })
    }

    fn context_params(&self) -> WhisperContextParameters<'static> {
        let mut params = WhisperContextParameters::default();
        params.dtw_parameters(DtwParameters {
            mode: self.dtw_mode(),
            ..DtwParameters::default()
        });
        #[cfg(any(feature = "whisper-cuda", feature = "whisper-vulkan"))]
        params.use_gpu(self.use_gpu).gpu_device(self.gpu_device);
        params
    }

    fn load_model(&mut self, path: &str) -> Result<(), G2gError> {
        let context =
            WhisperContext::new_with_params(path, self.context_params()).map_err(whisper_err)?;
        let state = context.create_state().map_err(whisper_err)?;
        self.model = Some(LoadedWhisper { context, state });
        self.model_path = Some(String::from(path));
        Ok(())
    }

    /// The device and DTW choices are fixed at load, so a loaded model loads again.
    fn reload_model(&mut self) -> Result<(), PropError> {
        match self.model_path.clone() {
            Some(path) => self.load_model(&path).map_err(|_| PropError::Value),
            None => Ok(()),
        }
    }

    /// The one input format: 16 kHz mono f32.
    pub fn input_caps() -> Caps {
        Caps::Audio {
            format: AudioFormat::PcmF32Le,
            channels: CHANNELS,
            sample_rate: SAMPLE_RATE,
            channel_layout: ChannelLayout::UNSPECIFIED,
        }
    }

    fn accepts_input(caps: &Caps) -> bool {
        matches!(
            caps,
            Caps::Audio {
                format: AudioFormat::PcmF32Le,
                channels: CHANNELS,
                sample_rate: SAMPLE_RATE,
                ..
            }
        )
    }

    pub fn text_caps() -> Caps {
        Caps::Text {
            format: TextFormat::Utf8,
        }
    }

    fn chunk_samples(&self) -> usize {
        ((self.chunk_seconds * f64::from(SAMPLE_RATE)) as usize).max(MIN_SAMPLES)
    }

    fn splits_words(&self) -> bool {
        self.word_timestamps || self.commit == WhisperCommit::Agreement
    }

    /// Transcribe `samples` as audio starting at `start_ns` on the input timeline.
    pub fn transcribe(&mut self, samples: &[f32], start_ns: u64) -> Result<Vec<Segment>, G2gError> {
        let words = self.splits_words();
        let dtw = self.dtw_preset != NO_DTW;
        let commit = self.commit;
        let Self {
            model,
            language,
            translate,
            threads,
            ..
        } = self;
        let model = model.as_mut().ok_or(G2gError::NotConfigured)?;

        let mut params = FullParams::new(SamplingStrategy::Greedy {
            best_of: GREEDY_BEST_OF,
        });
        params.set_language(Some(language.as_str()));
        params.set_translate(*translate);
        if *threads > 0 {
            params.set_n_threads(i32::try_from(*threads).unwrap_or(i32::MAX));
        }
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);
        if commit == WhisperCommit::Agreement {
            // whisper.cpp reads the silence at the end of a pass as [BLANK_AUDIO]
            params.set_suppress_nst(true);
        }
        if words {
            params.set_token_timestamps(true);
            params.set_max_len(ONE_WORD_SEGMENT_CHARACTERS);
            params.set_split_on_word(true);
        }

        model.state.full(params, samples).map_err(whisper_err)?;

        let first_special_token = model.context.token_eot();
        let mut segments = Vec::new();
        // centiseconds into the samples
        let mut spans: Vec<(u64, u64)> = Vec::new();
        for segment in model.state.as_iter() {
            let text = segment.to_str_lossy().map_err(whisper_err)?;
            let text = text.trim();
            if text.is_empty() {
                continue;
            }
            let t0 = u64::try_from(segment.start_timestamp()).unwrap_or(0);
            let t1 = u64::try_from(segment.end_timestamp()).unwrap_or(t0);
            let dtw_start = (0..segment.n_tokens())
                .filter_map(|index| segment.get_token(index))
                .find(|token| token.token_id() < first_special_token)
                .map(|token| token.token_data().t_dtw)
                .and_then(|t_dtw| u64::try_from(t_dtw).ok());
            let start = match dtw_start {
                Some(start) if dtw => start,
                _ => t0,
            };
            segments.push(String::from(text));
            spans.push((start, t1.max(start)));
        }
        // DTW gives each word one time, where it starts, so a word runs to the next one
        if dtw {
            for index in 1..spans.len() {
                let next_start = spans[index].0;
                let span = &mut spans[index - 1];
                span.1 = next_start.max(span.0);
            }
        }
        let at = |centiseconds: u64| centiseconds.saturating_mul(SEGMENT_TIMESTAMP_UNIT_NS);
        Ok(segments
            .into_iter()
            .zip(spans)
            .map(|(text, (t0, t1))| Segment {
                text,
                pts_ns: start_ns.saturating_add(at(t0)),
                duration_ns: at(t1 - t0),
            })
            .collect())
    }

    async fn push_segments(
        &mut self,
        segments: Vec<Segment>,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        if segments.is_empty() {
            return Ok(());
        }
        if !self.caps_emitted {
            out.push(PipelinePacket::CapsChanged(Self::text_caps()))
                .await?;
            self.caps_emitted = true;
        }
        for segment in segments {
            let frame = Frame::from_system_bytes(
                segment.text.into_bytes(),
                FrameTiming {
                    pts_ns: segment.pts_ns,
                    duration_ns: segment.duration_ns,
                    ..FrameTiming::default()
                },
                self.sequence,
            );
            self.sequence += 1;
            out.push(PipelinePacket::DataFrame(frame)).await?;
        }
        Ok(())
    }

    /// Transcribe every full window in the buffer, and the remainder too when
    /// `flush` is set.
    async fn drain(&mut self, flush: bool, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        let chunk = self.chunk_samples();
        while self.pcm.len() >= chunk {
            let window: Vec<f32> = self.pcm.drain(..chunk).collect();
            let start_ns = self.chunk_start_ns;
            self.chunk_start_ns += samples_to_ns(chunk);
            let segments = self.transcribe(&window, start_ns)?;
            self.push_segments(segments, out).await?;
        }
        if !flush || self.pcm.is_empty() {
            return Ok(());
        }
        let mut tail = core::mem::take(&mut self.pcm);
        let start_ns = self.chunk_start_ns;
        self.chunk_start_ns += samples_to_ns(tail.len());
        tail.resize(tail.len().max(MIN_SAMPLES), 0.0);
        let segments = self.transcribe(&tail, start_ns)?;
        self.push_segments(segments, out).await
    }

    // the words of a pass after the ones already emitted, found by time and by
    // leading words that repeat the end of what was emitted
    fn unemitted(&self, mut words: Vec<Segment>) -> Vec<Segment> {
        let Some(emitted_end_ns) = self.emitted_words.last().map(Segment::end_ns) else {
            return words;
        };
        words.retain(|word| word.pts_ns + EMITTED_WORD_SLACK_NS > emitted_end_ns);
        let near_start = words
            .iter()
            .take_while(|word| word.pts_ns < emitted_end_ns + REPEAT_SEARCH_NS)
            .count();
        let longest = near_start
            .min(self.emitted_words.len())
            .min(REPEAT_SEARCH_WORDS);
        let repeated = (1..=longest).rev().find(|count| {
            same_words(
                &self.emitted_words[self.emitted_words.len() - count..],
                &words[..*count],
            )
        });
        words.drain(..repeated.unwrap_or(0));
        words
    }

    fn drop_audio_before(&mut self, ns: u64) {
        let samples = ns_to_samples(ns.saturating_sub(self.chunk_start_ns)).min(self.pcm.len());
        self.pcm.drain(..samples);
        self.chunk_start_ns += samples_to_ns(samples);
    }

    async fn emit_words(
        &mut self,
        words: Vec<Segment>,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        if let Some(sentence_end) = words
            .iter()
            .rev()
            .find(|word| word.text.ends_with(SENTENCE_ENDS))
        {
            self.sentence_end_ns = Some(sentence_end.end_ns());
        }
        self.emitted_words.extend(words.iter().cloned());
        let keep_from = self.emitted_words.len().saturating_sub(REPEAT_SEARCH_WORDS);
        self.emitted_words.drain(..keep_from);
        self.push_segments(words, out).await
    }

    // whisper starts each pass at the start of the buffer, so it is cut only where a
    // sentence ended, or at the last step when nothing was said
    fn trim_agreement_buffer(&mut self, heard_words: bool) {
        if self.pcm.len() <= AGREEMENT_TRIM_SAMPLES {
            return;
        }
        if let Some(sentence_end_ns) = self.sentence_end_ns.take() {
            self.drop_audio_before(sentence_end_ns);
        } else if !heard_words {
            let keep = self.chunk_samples().min(self.pcm.len());
            self.pcm.drain(..self.pcm.len() - keep);
            self.chunk_start_ns += samples_to_ns(self.pcm.len() - keep);
        }
    }

    // emits the words this pass and the last one agree on and keeps the rest for the
    // next pass to confirm
    async fn agreement_pass(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        let audio = self.pcm.clone();
        let words = self.transcribe(&audio, self.chunk_start_ns)?;
        let mut words = self.unemitted(words);
        let heard_words = !words.is_empty();
        let agreed = if self.pcm.len() >= MAX_PASS_SAMPLES {
            words.len()
        } else {
            words
                .iter()
                .zip(&self.unconfirmed_words)
                .take_while(|(word, earlier)| word.spoken() == earlier.spoken())
                .count()
        };
        self.unconfirmed_words = words.split_off(agreed);
        self.emit_words(words, out).await?;
        self.trim_agreement_buffer(heard_words);
        Ok(())
    }

    async fn agreement_flush(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        self.unconfirmed_words.clear();
        if self.pcm.is_empty() {
            return Ok(());
        }
        let mut tail = core::mem::take(&mut self.pcm);
        let start_ns = self.chunk_start_ns;
        self.chunk_start_ns += samples_to_ns(tail.len());
        tail.resize(tail.len().max(MIN_SAMPLES), 0.0);
        let words = self.transcribe(&tail, start_ns)?;
        let words = self.unemitted(words);
        self.emit_words(words, out).await
    }

    async fn collect(&mut self, frame: &Frame, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        let bytes = frame
            .domain
            .as_system_slice()
            .ok_or(G2gError::UnsupportedDomain)?;
        if self.pcm.is_empty() {
            if let Some(pts_ns) = frame.timing.pts() {
                self.chunk_start_ns = pts_ns;
            }
        }
        let samples = bytes.as_chunks::<BYTES_PER_SAMPLE>().0;
        self.pcm
            .extend(samples.iter().map(|sample| f32::from_le_bytes(*sample)));
        match self.commit {
            WhisperCommit::Window => self.drain(false, out).await,
            WhisperCommit::Agreement => {
                self.samples_since_pass += samples.len();
                if self.samples_since_pass < self.chunk_samples() {
                    return Ok(());
                }
                self.samples_since_pass = 0;
                self.agreement_pass(out).await
            }
        }
    }
}

fn samples_to_ns(samples: usize) -> u64 {
    (samples as f64 / f64::from(SAMPLE_RATE) * NS_PER_SECOND) as u64
}

fn ns_to_samples(ns: u64) -> usize {
    (ns as f64 / NS_PER_SECOND * f64::from(SAMPLE_RATE)).round() as usize
}

fn whisper_err(error: WhisperError) -> G2gError {
    g2g_core::g2g_error!(
        g2g_core::log::Target::category(LOG_CATEGORY),
        "whisper.cpp call failed: {error}"
    );
    G2gError::Hardware(HardwareError::Other)
}

impl AsyncElement for WhisperTranscribe {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Whisper transcription",
            "Filter/Audio/Text",
            "Transcribes 16 kHz mono speech into timed text with whisper.cpp",
            "Aaron Boxer <boxerab@protonmail.com>",
        )
    }

    /// Reads the samples out of host memory, so it takes system frames only.
    fn input_domains(&self) -> DomainSet {
        DomainSet::only(MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        if Self::accepts_input(upstream_caps) {
            Ok(Self::text_caps())
        } else {
            Err(G2gError::CapsMismatch)
        }
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::DerivedOutput(Box::new(|input: &Caps| {
            if WhisperTranscribe::accepts_input(input) {
                CapsSet::one(WhisperTranscribe::text_caps())
            } else {
                CapsSet::from_alternatives(Vec::new())
            }
        }))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        if !Self::accepts_input(absolute_caps) {
            return Err(G2gError::CapsMismatch);
        }
        if self.model.is_none() {
            return Err(G2gError::NotConfigured);
        }
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            if !self.configured {
                return Err(G2gError::NotConfigured);
            }
            match packet {
                PipelinePacket::DataFrame(frame) => self.collect(&frame, out).await,
                // The element's own output caps come back from the runner and
                // must be forwarded; the audio input caps produce no packet.
                PipelinePacket::CapsChanged(caps) => {
                    if caps != Self::text_caps() {
                        return Ok(());
                    }
                    self.caps_emitted = true;
                    out.push(PipelinePacket::CapsChanged(caps))
                        .await
                        .map(|_| ())
                }
                // The runner forwards EOS after this returns, so the tail still
                // gets out in front of it.
                PipelinePacket::Eos => match self.commit {
                    WhisperCommit::Window => self.drain(true, out).await,
                    WhisperCommit::Agreement => self.agreement_flush(out).await,
                },
                PipelinePacket::Flush => {
                    self.pcm.clear();
                    self.samples_since_pass = 0;
                    self.unconfirmed_words.clear();
                    self.emitted_words.clear();
                    self.sentence_end_ns = None;
                    out.push(PipelinePacket::Flush).await.map(|_| ())
                }
                other => out.push(other).await.map(|_| ()),
            }
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        WHISPER_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "model" => {
                let path = value.as_str().ok_or(PropError::Type)?;
                // a path that does not load is a bad value, so the launch line fails loud
                self.load_model(path).map_err(|_| PropError::Value)
            }
            "language" => {
                self.language = String::from(value.as_str().ok_or(PropError::Type)?);
                Ok(())
            }
            "translate" => {
                self.translate = value.as_bool().ok_or(PropError::Type)?;
                Ok(())
            }
            "chunk-seconds" => {
                let seconds = value.as_double().ok_or(PropError::Type)?;
                if seconds <= 0.0 {
                    return Err(PropError::Value);
                }
                self.chunk_seconds = seconds;
                Ok(())
            }
            "threads" => {
                let threads = value.as_uint().ok_or(PropError::Type)?;
                self.threads = u32::try_from(threads).map_err(|_| PropError::Value)?;
                Ok(())
            }
            "word-timestamps" => {
                self.word_timestamps = value.as_bool().ok_or(PropError::Type)?;
                Ok(())
            }
            "commit" => {
                let nick = value.as_str().ok_or(PropError::Type)?;
                self.commit = WhisperCommit::from_nick(nick).ok_or(PropError::Value)?;
                Ok(())
            }
            "dtw-preset" => {
                let nick = value.as_str().ok_or(PropError::Type)?;
                let known = nick == NO_DTW || DTW_PRESETS.iter().any(|(name, _)| *name == nick);
                if !known {
                    return Err(PropError::Value);
                }
                self.dtw_preset = String::from(nick);
                self.reload_model()
            }
            #[cfg(any(feature = "whisper-cuda", feature = "whisper-vulkan"))]
            "use-gpu" => {
                self.use_gpu = value.as_bool().ok_or(PropError::Type)?;
                self.reload_model()
            }
            #[cfg(any(feature = "whisper-cuda", feature = "whisper-vulkan"))]
            "gpu-device" => {
                let device = value.as_uint().ok_or(PropError::Type)?;
                self.gpu_device = i32::try_from(device).map_err(|_| PropError::Value)?;
                self.reload_model()
            }
            _ => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "model" => Some(PropValue::Str(self.model_path.clone().unwrap_or_default())),
            "language" => Some(PropValue::Str(self.language.clone())),
            "translate" => Some(PropValue::Bool(self.translate)),
            "chunk-seconds" => Some(PropValue::Double(self.chunk_seconds)),
            "threads" => Some(PropValue::Uint(u64::from(self.threads))),
            "word-timestamps" => Some(PropValue::Bool(self.word_timestamps)),
            "commit" => Some(PropValue::Str(self.commit.nick().into())),
            "dtw-preset" => Some(PropValue::Str(self.dtw_preset.clone())),
            #[cfg(any(feature = "whisper-cuda", feature = "whisper-vulkan"))]
            "use-gpu" => Some(PropValue::Bool(self.use_gpu)),
            #[cfg(any(feature = "whisper-cuda", feature = "whisper-vulkan"))]
            "gpu-device" => u64::try_from(self.gpu_device).ok().map(PropValue::Uint),
            _ => None,
        }
    }
}

impl PadTemplates for WhisperTranscribe {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([
            PadTemplate::sink(CapsSet::one(Self::input_caps())),
            PadTemplate::source(CapsSet::one(Self::text_caps())),
        ])
    }
}

static WHISPER_PROPS: &[PropertySpec] = &[
    PropertySpec::new("model", PropKind::Str, "path to the ggml whisper model"),
    PropertySpec::new(
        "language",
        PropKind::Str,
        "spoken language as whisper names it, or auto to detect it",
    )
    .with_default(DEFAULT_LANGUAGE),
    PropertySpec::new(
        "translate",
        PropKind::Bool,
        "translate the speech to English instead of transcribing it",
    )
    .with_default("false"),
    PropertySpec::new(
        "chunk-seconds",
        PropKind::Double,
        "seconds of audio each transcription call covers, or between calls with commit=agreement",
    )
    .with_default(DEFAULT_CHUNK_SECONDS_TEXT),
    PropertySpec::new(
        "word-timestamps",
        PropKind::Bool,
        "emit one text frame per word with its own time",
    )
    .with_default("false"),
    PropertySpec::new(
        "commit",
        PropKind::Str,
        "window emits each window's text, agreement transcribes the unconfirmed audio again each step and emits one word per frame once two passes agree",
    )
    .with_default("window")
    .with_enum_values("window | agreement"),
    PropertySpec::new(
        "dtw-preset",
        PropKind::Str,
        "model size whose alignment heads time each word by DTW, none for whisper.cpp's token timestamps",
    )
    .with_default("none")
    .with_enum_values("none | tiny | tiny.en | base | base.en | small | small.en | medium | medium.en | large.v1 | large.v2 | large.v3 | large.v3.turbo"),
    PropertySpec::new(
        "threads",
        PropKind::Uint,
        "decoder threads, 0 for whisper.cpp's default",
    )
    .with_default("0"),
    #[cfg(any(feature = "whisper-cuda", feature = "whisper-vulkan"))]
    PropertySpec::new(
        "use-gpu",
        PropKind::Bool,
        "run on a GPU, false keeps whisper.cpp on the CPU",
    )
    .with_default("true"),
    #[cfg(any(feature = "whisper-cuda", feature = "whisper-vulkan"))]
    PropertySpec::new(
        "gpu-device",
        PropKind::Uint,
        "index of the GPU to run on, whisper.cpp falls back to the CPU past the last one",
    )
    .with_default("0"),
];
