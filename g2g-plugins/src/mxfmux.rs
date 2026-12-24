// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::borrow::Cow;
use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::vec::Vec;

use g2g_core::log::{short_type_name, Target};
use g2g_core::memory::{DomainSet, MemoryDomainKind};
use g2g_core::{
    g2g_error, g2g_warn, ByteStreamEncoding, Caps, CapsConstraint, CapsSet, ColorPrimaries,
    ColorRange, Colorimetry, ConfigureOutcome, Dim, ElementMetadata, Frame, FrameTiming, G2gError,
    MatrixCoefficients, MultiInputElement, OutputSink, PipelineClock, PipelinePacket, PixelAspect,
    ProResVariant, PropError, PropKind, PropValue, PropertySpec, Rate, TransferCharacteristics,
    VideoCodec,
};

use crate::annexb::{h264_nal_type, nal_units_any, strip_emulation_prevention};
use crate::bereader::be_u32;
use crate::display_aspect::display_aspect;
use crate::h264parse::{parse_h264_sps_head, H264Codec, H264_NAL_SPS};
use crate::jpeg2000::{
    codestream_of, image_size_fields, jpeg2000_frame_length, ImageSize, Jp2Header,
};
use crate::livemux::{wall_clock_ns, LiveMuxDeadline, LIVE_MUX_LATENCY_PROPERTY};
use crate::matroska::{has_prores_frame_header, prores_frame_with_header, PRORES_FRAME_HEADER_LEN};
use crate::mpeg2video::{parse_sequence_header, sequence_colorimetry, sequence_profile};
use crate::mux::{
    push_muxed_bytes, push_muxed_overwrite, refused_input, refused_input_because,
    FirstSegmentTimeline,
};
use crate::mxf::{Rational, PRORES_CODING};
use crate::mxfd10::{D10Format, D10_SOUND_RATE_HZ, MAX_D10_SOUND_CHANNELS};
use crate::mxfwrite::{
    edit_rate, AvcProfile, ChromaSubsampling, CodingLabel, ContentPackage, FileIdentity, MxfWriter,
    PictureCoding, PictureComponents, PictureEssence, PictureScan, SoundEssence, SoundMapping,
    Vc3Raster,
};
use crate::nalparse::NalCodec;

// sound alone is cut at ffmpeg's and gst's default picture rate
const SOUND_ONLY_EDIT_RATE: Rational = Rational {
    numerator: 25,
    denominator: 1,
};
// gst's qtmux fills or cuts raw audio that drifts further than this from its timestamps
const MAX_SOUND_DRIFT_NS: u64 = 40_000_000;
const HOUR_NS: u64 = 3_600_000_000_000;
// the pictures cut off silence that outlasts them, and a wrapped MPEG timestamp jumps by 26.5 hours
const MAX_JUMP_BESIDE_PICTURE_NS: u64 = 24 * HOUR_NS;
// nothing cuts off the silence of a file of sound
const MAX_JUMP_OF_SOUND_ALONE_NS: u64 = HOUR_NS;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PictureFormat {
    codec: VideoCodec,
    // `None` where the caps leave it open, as those of an MPEG-TS do
    size: Option<(u32, u32)>,
    pixel_aspect: PixelAspect,
    colorimetry: Colorimetry,
    edit_rate: Option<Rational>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InputFormat {
    Picture(PictureFormat),
    Sound(SoundEssence),
}

impl InputFormat {
    fn of(caps: &Caps) -> Option<Self> {
        match caps {
            Caps::CompressedVideo {
                codec:
                    codec @ (VideoCodec::H264
                    | VideoCodec::Mpeg2
                    | VideoCodec::Jpeg2000
                    | VideoCodec::DnxHd
                    | VideoCodec::ProRes { .. }),
                width,
                height,
                framerate,
                pixel_aspect,
                colorimetry,
                ..
            } => Some(Self::Picture(PictureFormat {
                codec: *codec,
                size: match (width, height) {
                    (Dim::Fixed(width), Dim::Fixed(height)) => Some((*width, *height)),
                    _ => None,
                },
                pixel_aspect: *pixel_aspect,
                colorimetry: *colorimetry,
                edit_rate: match framerate {
                    Rate::Fixed(framerate) => edit_rate(*framerate),
                    _ => None,
                },
            })),
            Caps::Audio {
                format,
                channels,
                sample_rate,
                ..
            } => SoundEssence::new(*format, *channels, *sample_rate).map(Self::Sound),
            _ => None,
        }
    }
}

#[derive(Debug)]
enum SoundRun {
    // a sample count, so a long gap costs no memory
    Silence(u64),
    Samples(VecDeque<u8>),
}

#[derive(Debug)]
struct SoundTrack {
    input: usize,
    essence: SoundEssence,
    // held until the file's start time is known
    arrived: Vec<Frame>,
    // waiting for their edit unit
    runs: VecDeque<SoundRun>,
    pending_samples: u64,
    placed_samples: u64,
    // how far this track's timestamps have jumped without a gap being written for it
    jumped_ns: i128,
    started: bool,
    ended: bool,
}

impl SoundTrack {
    fn new(input: usize, essence: SoundEssence) -> Self {
        Self {
            input,
            essence,
            arrived: Vec::new(),
            runs: VecDeque::new(),
            pending_samples: 0,
            placed_samples: 0,
            jumped_ns: 0,
            started: false,
            ended: false,
        }
    }

    fn samples_in(&self, ns: i128) -> i128 {
        const SECOND_NS: i128 = 1_000_000_000;
        (ns * i128::from(self.essence.sample_rate) + SECOND_NS / 2).div_euclid(SECOND_NS)
    }

    // how many samples after the last placed one `pts_ns` is, negative for an overlap
    fn samples_ahead(&mut self, pts_ns: u64, start_ns: i128, max_jump_ns: u64) -> i128 {
        let since_start_ns = i128::from(pts_ns) - start_ns;
        let placed = i128::from(self.placed_samples);
        let ahead = self.samples_in(since_start_ns - self.jumped_ns) - placed;
        if ahead.abs() <= self.samples_in(max_jump_ns.into()) {
            return ahead;
        }
        let placed_ns = placed * 1_000_000_000 / i128::from(self.essence.sample_rate);
        self.jumped_ns = since_start_ns - placed_ns;
        g2g_warn!(
            Target::category(short_type_name::<MxfMux>()),
            "a sound timestamp jumps by {ahead} samples, its sound follows on without a gap"
        );
        0
    }

    fn place(&mut self, bytes: &[u8], pts_ns: Option<u64>, start_ns: i128, max_jump_ns: u64) {
        let ahead = pts_ns.map_or(0, |pts_ns| {
            self.samples_ahead(pts_ns, start_ns, max_jump_ns)
        });
        // the first samples go exactly where their timestamp says
        let drift = match self.placed_samples {
            0 => 0,
            _ => self.samples_in(MAX_SOUND_DRIFT_NS.into()),
        };
        let mut kept = bytes;
        if ahead > drift {
            self.queue(SoundRun::Silence(ahead as u64), ahead as u64);
        } else if ahead < -drift {
            let overlap_bytes = ahead.unsigned_abs() as usize * self.essence.block_bytes();
            kept = &bytes[overlap_bytes.min(bytes.len())..];
        }
        let samples = (kept.len() / self.essence.block_bytes()) as u64;
        if samples > 0 {
            self.queue(SoundRun::Samples(kept.iter().copied().collect()), samples);
        }
    }

    fn queue(&mut self, run: SoundRun, samples: u64) {
        self.runs.push_back(run);
        self.pending_samples += samples;
        self.placed_samples += samples;
    }

    // silence stands in for samples that never came
    fn take(&mut self, samples: u64) -> Vec<u8> {
        let block = self.essence.block_bytes();
        let silence = self.essence.mapping.silence();
        let wanted_bytes = samples as usize * block;
        let mut bytes = Vec::with_capacity(wanted_bytes);
        while bytes.len() < wanted_bytes {
            let left_bytes = wanted_bytes - bytes.len();
            let left = (left_bytes / block) as u64;
            match self.runs.front_mut() {
                Some(SoundRun::Silence(run)) if *run > left => {
                    *run -= left;
                    bytes.resize(wanted_bytes, silence);
                }
                Some(SoundRun::Silence(run)) => {
                    bytes.resize(bytes.len() + *run as usize * block, silence);
                    self.runs.pop_front();
                }
                Some(SoundRun::Samples(run)) => {
                    bytes.extend(run.drain(..left_bytes.min(run.len())));
                    if run.is_empty() {
                        self.runs.pop_front();
                    }
                }
                None => {
                    self.placed_samples += left;
                    self.pending_samples += left;
                    bytes.resize(wanted_bytes, silence);
                }
            }
        }
        self.pending_samples -= samples;
        bytes
    }
}

#[derive(Debug, Default)]
struct PictureTrack {
    frames: VecDeque<Frame>,
    ended: bool,
}

// where an input's frames go
#[derive(Debug, Clone, Copy)]
enum Route {
    Picture,
    Sound(usize),
}

/// # Example
///
/// ```no_run
/// use g2g_plugins::mxfmux::MxfMux;
///
/// // one picture and one sound input
/// let mux = MxfMux::new(2);
/// ```
#[derive(Debug)]
pub struct MxfMux {
    formats: Vec<Option<InputFormat>>,
    pcm_mapping: SoundMapping,
    d10: bool,
    // set by the first packet, once every input has its format
    routes: Vec<Route>,
    picture: Option<PictureTrack>,
    sounds: Vec<SoundTrack>,
    timelines: Vec<FirstSegmentTimeline>,
    // on the timeline of the input `timeline_input` gives
    start_ns: Option<i128>,
    writer: Option<MxfWriter>,
    finished: bool,
    deadline: LiveMuxDeadline,
    emitted: u64,
}

impl MxfMux {
    pub fn new(inputs: usize) -> Self {
        assert!(inputs > 0, "MxfMux needs at least one input");
        Self {
            formats: alloc::vec![None; inputs],
            pcm_mapping: SoundMapping::Wave,
            d10: false,
            routes: Vec::new(),
            picture: None,
            sounds: Vec::new(),
            timelines: alloc::vec![FirstSegmentTimeline::default(); inputs],
            start_ns: None,
            writer: None,
            finished: false,
            deadline: LiveMuxDeadline::default(),
            emitted: 0,
        }
    }

    fn output_caps_value() -> Caps {
        Caps::ByteStream {
            encoding: ByteStreamEncoding::Mxf,
        }
    }

    fn picture_format(&self) -> Option<PictureFormat> {
        self.formats.iter().find_map(|format| match format {
            Some(InputFormat::Picture(picture)) => Some(*picture),
            _ => None,
        })
    }

    fn route_inputs(&mut self) -> Result<(), G2gError> {
        if !self.routes.is_empty() {
            return Ok(());
        }
        for (input, format) in self.formats.iter().enumerate() {
            let route = match format.ok_or(G2gError::NotConfigured)? {
                InputFormat::Picture(_) => {
                    self.picture = Some(PictureTrack::default());
                    Route::Picture
                }
                InputFormat::Sound(essence) => {
                    self.sounds.push(SoundTrack::new(input, essence));
                    Route::Sound(self.sounds.len() - 1)
                }
            };
            self.routes.push(route);
        }
        Ok(())
    }

    fn accept(&mut self, input: usize, frame: Frame) -> Result<(), G2gError> {
        match self.routes[input] {
            Route::Picture => {
                if let Some(picture) = self.picture.as_mut() {
                    picture.frames.push_back(frame);
                }
            }
            Route::Sound(sound) => {
                self.sounds[sound].started = true;
                self.sounds[sound].arrived.push(frame);
            }
        }
        self.place_sound()
    }

    // the first picture starts the file, or the earliest sound when there is no picture
    fn start_time(&self) -> Option<i128> {
        if let Some(picture) = &self.picture {
            let first = picture.frames.front()?;
            return Some(first.timing.pts().unwrap_or(0).into());
        }
        let first_times = self.sounds.iter().filter_map(|sound| {
            let pts_ns = sound.arrived.first()?.timing.pts()?;
            Some(i128::from(pts_ns) + self.shift_ns(sound.input))
        });
        self.every_sound_started()
            .then(|| first_times.min().unwrap_or(0))
    }

    fn timeline_input(&self) -> usize {
        let is_picture = |route: &Route| matches!(route, Route::Picture);
        self.routes.iter().position(is_picture).unwrap_or(0)
    }

    // the inputs line up by running time, as in gst's mxfmux
    fn shift_ns(&self, input: usize) -> i128 {
        self.timelines[input].shift_onto(&self.timelines[self.timeline_input()])
    }

    fn every_sound_started(&self) -> bool {
        self.sounds.iter().all(|sound| sound.started || sound.ended)
    }

    fn has_started(&self, input: usize) -> bool {
        match self.routes.get(input) {
            Some(Route::Picture) => self.start_ns.is_some(),
            Some(Route::Sound(sound)) => self.sounds[*sound].started,
            None => false,
        }
    }

    fn next_picture_is_due(&self, now_ns: Option<u64>) -> bool {
        self.picture
            .as_ref()
            .and_then(|picture| picture.frames.front())
            .is_some_and(|frame| self.deadline.is_due(frame, now_ns))
    }

    fn place_sound(&mut self) -> Result<(), G2gError> {
        self.start_ns = self.start_ns.or_else(|| self.start_time());
        let Some(start_ns) = self.start_ns else {
            return Ok(());
        };
        let max_jump_ns = match self.picture {
            Some(_) => MAX_JUMP_BESIDE_PICTURE_NS,
            None => MAX_JUMP_OF_SOUND_ALONE_NS,
        };
        for index in 0..self.sounds.len() {
            let start_ns = start_ns - self.shift_ns(self.sounds[index].input);
            let sound = &mut self.sounds[index];
            for frame in core::mem::take(&mut sound.arrived) {
                let bytes = frame
                    .domain
                    .require_system_slice(short_type_name::<Self>())?;
                sound.place(bytes, frame.timing.pts(), start_ns, max_jump_ns);
            }
        }
        Ok(())
    }

    fn end_input(&mut self, input: usize) -> Result<(), G2gError> {
        match self.routes[input] {
            Route::Picture => {
                let started = self.start_ns.is_some();
                match self.picture.as_mut() {
                    // a picture input that sent nothing leaves a file of sound
                    Some(_) if !started => self.picture = None,
                    Some(picture) => picture.ended = true,
                    None => {}
                }
            }
            Route::Sound(sound) => self.sounds[sound].ended = true,
        }
        self.place_sound()
    }

    fn all_ended(&self) -> bool {
        self.picture.as_ref().is_none_or(|picture| picture.ended)
            && self.sounds.iter().all(|sound| sound.ended)
    }

    fn open_file(&mut self) -> Result<Vec<u8>, G2gError> {
        let muxer = short_type_name::<Self>();
        let first_picture = self
            .picture
            .as_ref()
            .and_then(|picture| picture.frames.front());
        let picture = match (first_picture, self.picture_format()) {
            (Some(frame), Some(format)) => {
                let unit = frame.domain.require_system_slice(muxer)?;
                let refused = |reason| refused_picture(muxer, reason);
                let format = with_sequence_header(format, unit);
                if self.d10 {
                    let d10 = D10Format::of(unit).map_err(refused)?;
                    check_d10_sound(&self.sounds).map_err(refused)?;
                    for sound in &mut self.sounds {
                        sound.essence.mapping = SoundMapping::D10(d10);
                    }
                    let picture = d10_picture(format, d10).map_err(refused)?;
                    Some((d10.edit_rate(), picture))
                } else {
                    let picture = picture_essence(format, unit).map_err(refused)?;
                    let rate = picture_rate(format, &frame.timing).map_err(refused)?;
                    Some((rate, picture))
                }
            }
            _ if self.d10 => {
                return Err(refused_picture(
                    muxer,
                    "a D-10 file needs an MPEG-2 picture",
                ))
            }
            _ => None,
        };
        let sounds = self.sounds.iter().map(|sound| sound.essence).collect();
        let (edit_rate, picture) = match picture {
            Some((edit_rate, picture)) => (edit_rate, Some(picture)),
            None => (SOUND_ONLY_EDIT_RATE, None),
        };
        let mut writer = MxfWriter::new(file_identity(), edit_rate, picture, sounds);
        let opening = writer.opening();
        self.writer = Some(writer);
        Ok(opening)
    }

    // the samples of each sound in the next edit unit, `None` while one has to wait
    fn next_unit_samples(&self, now_ns: Option<u64>) -> Option<Vec<u64>> {
        let writer = self.writer.as_ref()?;
        let unit = writer.units();
        let mut samples: Vec<u64> = (0..self.sounds.len())
            .map(|sound| writer.first_sample(sound, unit + 1) - writer.first_sample(sound, unit))
            .collect();
        let next_picture = self
            .picture
            .as_ref()
            .and_then(|picture| picture.frames.front());
        let due = self.next_picture_is_due(now_ns);
        let full = |(sound, wanted): (&SoundTrack, &u64)| {
            sound.ended || due || sound.pending_samples >= *wanted
        };
        let waits_for_picture = self.picture.is_some() && next_picture.is_none();
        if waits_for_picture || !self.sounds.iter().zip(&samples).all(full) {
            return None;
        }
        if self.picture.is_none() {
            let most_left = self
                .sounds
                .iter()
                .map(|sound| sound.pending_samples)
                .max()?;
            if most_left == 0 {
                return None;
            }
            // the last edit unit of a file of sound is as long as its sound
            if self.all_ended() {
                for wanted in &mut samples {
                    *wanted = (*wanted).min(most_left);
                }
            }
        }
        Some(samples)
    }

    async fn write_ready_units(
        &mut self,
        now_ns: Option<u64>,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        if self.start_ns.is_none() {
            return Ok(());
        }
        let mut opening = Vec::new();
        if self.writer.is_none() {
            // decoders send their real format ahead of their first frame, and the header has every format
            if !self.every_sound_started() && !self.next_picture_is_due(now_ns) {
                return Ok(());
            }
            opening = self.open_file()?;
        }
        if !opening.is_empty() {
            push_muxed_bytes(out, opening, FrameTiming::default(), &mut self.emitted).await?;
        }
        let format = self.picture_format();
        while let Some(samples) = self.next_unit_samples(now_ns) {
            let sounds = self
                .sounds
                .iter_mut()
                .zip(samples)
                .map(|(sound, wanted)| sound.take(wanted))
                .collect();
            let frame = self
                .picture
                .as_mut()
                .and_then(|picture| picture.frames.pop_front());
            let muxer = short_type_name::<Self>();
            let picture = match &frame {
                Some(frame) => Some(frame.domain.require_system_slice(muxer)?),
                None => None,
            };
            let picture = match (picture, format) {
                (Some(picture), Some(format)) => {
                    Some(stored_picture(format.codec, picture).ok_or_else(|| {
                        g2g_error!(Target::category(muxer), "a picture is no JPEG 2000 image");
                        G2gError::CapsMismatch
                    })?)
                }
                _ => None,
            };
            let writer = self.writer.as_mut().ok_or(G2gError::NotConfigured)?;
            if let (Some(d10), Some(frame), Some(picture)) = (writer.d10(), &frame, &picture) {
                if picture.len() > d10.picture_bytes || !frame.timing.keyframe {
                    return Err(refused_picture(
                        muxer,
                        "a D-10 picture is an I-picture no larger than its bit rate gives",
                    ));
                }
            }
            let timing = match &frame {
                Some(frame) => FrameTiming {
                    pts_ns: frame.timing.pts_ns,
                    duration_ns: frame.timing.duration_ns,
                    keyframe: frame.timing.keyframe || writer.is_intra_only(),
                    ..FrameTiming::default()
                },
                None => FrameTiming {
                    keyframe: true,
                    ..FrameTiming::default()
                },
            };
            let package = writer.content_package(ContentPackage {
                picture: picture.as_deref(),
                sounds,
                pts_ns: frame.as_ref().and_then(|frame| frame.timing.pts()),
                keyframe: timing.keyframe,
            });
            push_muxed_bytes(out, package, timing, &mut self.emitted).await?;
        }
        Ok(())
    }

    async fn finish(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        self.finished = true;
        let Some(writer) = &self.writer else {
            return Ok(());
        };
        let muxer = short_type_name::<Self>();
        for (index, sound) in self.sounds.iter().enumerate() {
            let left = sound.pending_samples;
            if left > 0 {
                g2g_warn!(
                    Target::category(muxer),
                    "sound {index} is {left} samples longer than the picture, which are not written"
                );
            }
        }
        let ending = writer.ending().inspect_err(|_| {
            g2g_error!(
                Target::category(muxer),
                "a picture is shown over 127 frames from where it is stored"
            );
        })?;
        push_muxed_bytes(
            out,
            ending.footer,
            FrameTiming::default(),
            &mut self.emitted,
        )
        .await?;
        push_muxed_overwrite(out, 0, ending.header, self.emitted).await
    }
}

// a demuxer that found no rate in its file leaves the caps at the slowest rate they allow
fn picture_rate(format: PictureFormat, first: &FrameTiming) -> Result<Rational, &'static str> {
    const UNKNOWN_RATE: Rational = Rational {
        numerator: 1,
        denominator: 1,
    };
    const Q16_SECOND_NS: u64 = 1_000_000_000 << 16;
    let measured = Q16_SECOND_NS
        .checked_div(first.duration_ns)
        .and_then(|framerate| edit_rate(u32::try_from(framerate).ok()?));
    let known = format.edit_rate.filter(|rate| *rate != UNKNOWN_RATE);
    known
        .or(measured)
        .or(format.edit_rate)
        .ok_or("its caps, its headers and its duration give no frame rate")
}

// a caps size leaves out the blanking lines of a D-10 picture, and the caps of some demuxers no size, rate or pixel aspect
fn with_sequence_header(format: PictureFormat, unit: &[u8]) -> PictureFormat {
    let of_header = match format.codec {
        VideoCodec::Mpeg2 => parse_sequence_header(unit).map(|sequence| PictureFormat {
            codec: format.codec,
            size: Some((sequence.width, sequence.height)),
            pixel_aspect: sequence.pixel_aspect,
            colorimetry: sequence_colorimetry(unit),
            edit_rate: edit_rate(sequence.framerate_q16),
        }),
        VideoCodec::H264 if format.size.is_none() => {
            H264Codec::extract_sps_info(unit).map(|sps| PictureFormat {
                codec: format.codec,
                size: Some((sps.width, sps.height)),
                pixel_aspect: sps.pixel_aspect,
                colorimetry: sps.colorimetry,
                edit_rate: sps.framerate.and_then(edit_rate),
            })
        }
        _ => None,
    };
    let Some(of_header) = of_header else {
        return format;
    };
    PictureFormat {
        pixel_aspect: match format.pixel_aspect {
            PixelAspect::Any => of_header.pixel_aspect,
            known => known,
        },
        colorimetry: known_colorimetry(format.colorimetry, of_header.colorimetry),
        edit_rate: format.edit_rate.or(of_header.edit_rate),
        ..of_header
    }
}

fn refused_picture(muxer: &'static str, reason: &str) -> G2gError {
    g2g_error!(
        Target::category(muxer),
        "cannot write the picture: {reason}"
    );
    G2gError::CapsMismatch
}

fn check_d10_sound(sounds: &[SoundTrack]) -> Result<(), &'static str> {
    let fits = |sound: &SoundTrack| {
        let SoundEssence {
            mapping,
            sample_bytes,
            channels,
            sample_rate,
        } = sound.essence;
        mapping == SoundMapping::Wave
            && sample_bytes <= AES3_SAMPLE_BYTES
            && channels <= MAX_D10_SOUND_CHANNELS
            && sample_rate == D10_SOUND_RATE_HZ
    };
    if sounds.len() > 1 || !sounds.iter().all(fits) {
        return Err("D-10 has one sound track, 16 or 24-bit PCM at 48 kHz in up to 8 channels");
    }
    Ok(())
}

// smpte st 386 annex a
fn d10_picture(format: PictureFormat, d10: D10Format) -> Result<PictureEssence, &'static str> {
    const TYPE_D10_CODING: [u8; 3] = [0x01, 0x02, 0x01];
    let [compression, profile, d10_family] = TYPE_D10_CODING;
    let (width, height) = picture_size(format)?;
    Ok(PictureEssence {
        width,
        height,
        aspect_ratio: aspect_ratio(format)?,
        coding_label: CodingLabel {
            version: 0x01,
            coding: [compression, profile, d10_family, d10.number],
        },
        colorimetry: Colorimetry {
            range: ColorRange::Limited,
            ..format.colorimetry
        },
        components: PictureComponents::LumaAndChroma {
            depth: 8,
            subsampling: ChromaSubsampling::of_chroma_format(2),
        },
        scan: PictureScan::FieldsFrom(1),
        coding: PictureCoding::D10(d10),
    })
}

fn picture_size(format: PictureFormat) -> Result<(u32, u32), &'static str> {
    format
        .size
        .ok_or("neither its caps nor its headers give its size")
}

fn aspect_ratio(format: PictureFormat) -> Result<(u32, u32), &'static str> {
    let (width, height) = picture_size(format)?;
    display_aspect(width, height, format.pixel_aspect)
        .and_then(|(across, down)| Some((u32::try_from(across).ok()?, u32::try_from(down).ok()?)))
        .ok_or("its size has no aspect ratio")
}

fn picture_essence(format: PictureFormat, unit: &[u8]) -> Result<PictureEssence, &'static str> {
    let (width, height) = picture_size(format)?;
    let aspect_ratio = aspect_ratio(format)?;
    let CodedPicture {
        coding_label,
        colorimetry,
        components,
        scan,
        coding,
    } = match format.codec {
        VideoCodec::Mpeg2 => mpeg2_picture(unit).ok_or("it has no MPEG video sequence header")?,
        VideoCodec::Jpeg2000 => jpeg2000_picture(unit, format.colorimetry)?,
        VideoCodec::ProRes { variant } => prores_picture(unit, variant)?,
        VideoCodec::DnxHd => vc3_picture(unit)?,
        _ => avc_picture(unit).ok_or("it has no SPS")?,
    };
    // smpte st 2019-1 table c.1: every high definition raster is shown 16:9
    let aspect_ratio = match coding {
        PictureCoding::Vc3 {
            raster: Vc3Raster::HighDefinition,
        } => (16, 9),
        _ => aspect_ratio,
    };
    Ok(PictureEssence {
        width,
        height,
        aspect_ratio,
        coding_label,
        colorimetry: known_colorimetry(format.colorimetry, colorimetry),
        components,
        scan,
        coding,
    })
}

// what the first coded picture says about its stream
struct CodedPicture {
    coding_label: CodingLabel,
    colorimetry: Colorimetry,
    components: PictureComponents,
    scan: PictureScan,
    coding: PictureCoding,
}

fn known_colorimetry(of_caps: Colorimetry, of_picture: Colorimetry) -> Colorimetry {
    match of_caps {
        Colorimetry::UNKNOWN => of_picture,
        known => known,
    }
}

fn interlaced_unless(progressive: bool) -> PictureScan {
    match progressive {
        true => PictureScan::Progressive,
        false => PictureScan::Interlaced,
    }
}

fn mpeg2_picture(unit: &[u8]) -> Option<CodedPicture> {
    let header = parse_sequence_header(unit)?;
    let profile = sequence_profile(unit);
    let profile_and_level = profile.as_ref().map_or(0, |found| found.profile_and_level);
    Some(CodedPicture {
        coding_label: CodingLabel {
            version: 0x03,
            coding: mpeg2_coding(profile_and_level),
        },
        colorimetry: Colorimetry::UNKNOWN,
        components: PictureComponents::LumaAndChroma {
            depth: 8,
            subsampling: ChromaSubsampling::of_chroma_format(
                profile.map_or(1, |found| found.chroma_format),
            ),
        },
        scan: interlaced_unless(header.progressive),
        coding: PictureCoding::Mpeg2,
    })
}

fn avc_picture(unit: &[u8]) -> Option<CodedPicture> {
    let sps = nal_units_any(unit).find(|nal| h264_nal_type(nal) == Some(H264_NAL_SPS))?;
    let rbsp = strip_emulation_prevention(sps.get(1..)?);
    let (head, _) = parse_h264_sps_head(&rbsp)?;
    Some(CodedPicture {
        coding_label: CodingLabel {
            version: 0x0a,
            coding: avc_coding(head.profile_idc),
        },
        colorimetry: Colorimetry::UNKNOWN,
        components: PictureComponents::LumaAndChroma {
            depth: head.bit_depth_luma_minus8 + 8,
            subsampling: ChromaSubsampling::of_chroma_format(head.chroma_format_idc),
        },
        scan: interlaced_unless(head.poc.frame_mbs_only_flag),
        coding: PictureCoding::Avc(AvcProfile {
            profile: head.profile_idc,
            level: head.level_idc,
        }),
    })
}

fn jpeg2000_picture(image: &[u8], colorimetry: Colorimetry) -> Result<CodedPicture, &'static str> {
    const NO_CODESTREAM: &str = "it has no JPEG 2000 codestream";
    let header = Jp2Header::of(image);
    if header.palette {
        return Err("its JP2 palette is outside the codestream, which is all an MXF file has");
    }
    let codestream = codestream_of(image).ok_or(NO_CODESTREAM)?;
    let size = ImageSize::of_codestream(codestream).ok_or(NO_CODESTREAM)?;
    let colorimetry = known_colorimetry(colorimetry, header.colorimetry);
    let depth = size.components.iter().map(|c| c.precision).max();
    let depth = depth.ok_or(NO_CODESTREAM)?;
    // smpte st 377-1 annex g: X', Y' and Z' of digital cinema
    const CINEMA_COMPONENTS: &[u8] = &[0xd8, 0xd9, 0xda];
    let letters: Option<&[u8]> = match size.sampling(colorimetry) {
        "XYZ" => Some(CINEMA_COMPONENTS),
        "RGB" => Some(b"RGB"),
        "RGBA" => Some(b"RGBA"),
        "" => return Err("its JPEG 2000 components are no picture layout"),
        _ => None,
    };
    let components = match letters {
        Some(letters) => PictureComponents::PixelLayout(
            letters.iter().flat_map(|&letter| [letter, depth]).collect(),
        ),
        None => {
            let (across, down) = size.chroma_shift().unwrap_or((0, 0));
            PictureComponents::LumaAndChroma {
                depth: depth.into(),
                subsampling: ChromaSubsampling {
                    horizontal: 1 << across,
                    vertical: 1 << down,
                },
            }
        }
    };
    Ok(CodedPicture {
        coding_label: jpeg2000_coding(size.capabilities),
        colorimetry,
        components,
        // a codestream says nothing about fields
        scan: PictureScan::Progressive,
        coding: PictureCoding::Jpeg2000 {
            image_size: image_size_fields(codestream).ok_or(NO_CODESTREAM)?.to_vec(),
        },
    })
}

// the 2K and 4K cinema profiles have their labels, any other Rsiz gets the one ffmpeg writes for JPEG 2000
fn jpeg2000_coding(capabilities: u16) -> CodingLabel {
    let (version, profile) = match capabilities {
        3 => (0x09, 0x03),
        4 => (0x09, 0x04),
        _ => (0x07, 0x00),
    };
    CodingLabel {
        version,
        coding: [0x03, 0x01, 0x01, profile],
    }
}

// smpte rdd 36: what a ProRes frame header says, smpte rdd 44: how an MXF file states it
fn prores_picture(frame: &[u8], variant: ProResVariant) -> Result<CodedPicture, &'static str> {
    const FRAME_FLAGS_AT: usize = 12;
    const COLOR_AT: usize = 14;
    const CHROMA_422: u8 = 2;
    const CHROMA_444: u8 = 3;
    let header = match has_prores_frame_header(frame) {
        true => &frame[PRORES_FRAME_HEADER_LEN..],
        false => frame,
    };
    const CUT: &str = "its frame is cut";
    let flags = header.get(FRAME_FLAGS_AT).ok_or(CUT)?;
    let color = header.get(COLOR_AT..).and_then(|color| color.first_chunk());
    let &[primaries, transfer, matrix] = color.ok_or(CUT)?;
    let (depth, chroma_format) = match flags >> 6 {
        CHROMA_422 => (10, CHROMA_422),
        CHROMA_444 => (12, CHROMA_444),
        _ => return Err("its ProRes frame header has no chroma format"),
    };
    let scan = match flags >> 2 & 0b11 {
        0 => PictureScan::Progressive,
        1 => PictureScan::FieldsFrom(1),
        2 => PictureScan::FieldsFrom(2),
        _ => return Err("its ProRes frame header has no field order"),
    };
    let label = ProResVariant::ALL
        .iter()
        .position(|known| *known == variant);
    let label = label.ok_or("its ProRes profile has no label")? as u8 + 1;
    let [compression, family] = PRORES_CODING;
    Ok(CodedPicture {
        coding_label: CodingLabel {
            version: 0x0d,
            coding: [compression, family, label, 0x00],
        },
        colorimetry: Colorimetry {
            range: ColorRange::Unknown,
            primaries: ColorPrimaries::from_cicp(primaries),
            transfer: TransferCharacteristics::from_cicp(transfer),
            matrix: MatrixCoefficients::from_cicp(matrix),
        },
        components: PictureComponents::LumaAndChroma {
            depth,
            subsampling: ChromaSubsampling::of_chroma_format(chroma_format.into()),
        },
        scan,
        coding: PictureCoding::ProRes,
    })
}

// smpte st 2019-1 7.2: a VC-3 frame header, smpte st 2019-4: how an MXF file states it
fn vc3_picture(frame: &[u8]) -> Result<CodedPicture, &'static str> {
    const VERSION_AT: usize = 0x04;
    const ALPHA_AT: usize = 0x07;
    const DEPTH_AT: usize = 0x21;
    const SCAN_AT: usize = 0x22;
    const COMPRESSION_ID_AT: usize = 0x28;
    const COLOR_AT: usize = 0x2c;
    const INTERLACED: u8 = 1 << 2;
    const COMPRESSION_IDS: [u32; 20] = [
        1235, 1237, 1238, 1241, 1242, 1243, 1244, 1250, 1251, 1252, 1253, 1256, 1258, 1259, 1260,
        1270, 1271, 1272, 1273, 1274,
    ];
    const FIRST_RESOLUTION_INDEPENDENT_ID: u32 = 1270;
    const VARIANT_ZERO_ID: u32 = 1234;
    const NO_HEADER: &str = "it has no VC-3 frame header";
    let header: &[u8; COLOR_AT + 1] = frame.first_chunk().ok_or(NO_HEADER)?;
    let compression_id = be_u32(header, COMPRESSION_ID_AT).ok_or(NO_HEADER)?;
    if !(1..=3).contains(&header[VERSION_AT]) || !COMPRESSION_IDS.contains(&compression_id) {
        return Err(NO_HEADER);
    }
    if header[ALPHA_AT] & 1 == 1 {
        return Err("its VC-3 alpha channel has no place in the descriptor");
    }
    let depth = match header[DEPTH_AT] >> 5 {
        1 => 8,
        2 => 10,
        3 => 12,
        _ => return Err("its VC-3 frame header has no bit depth"),
    };
    let chroma_format = match header[COLOR_AT] >> 5 & 0b11 {
        0 => 2,
        1 => 1,
        // smpte st 2019-1 sets the lowest bit for RGB, and ffmpeg sets it for YCbCr
        2 => return Err("a 4:4:4 VC-3 frame can be RGB or YCbCr"),
        _ => return Err("its VC-3 frame header has no chroma format"),
    };
    let colorimetry = match header[COLOR_AT] >> 1 & 0b11 {
        0 => Colorimetry::BT709,
        1 => Colorimetry::BT2020,
        _ => Colorimetry::UNKNOWN,
    };
    Ok(CodedPicture {
        coding_label: CodingLabel {
            // the labels register added these to the ones of its version 10 later
            version: match compression_id {
                1244 | 1256.. => 0x0d,
                _ => 0x0a,
            },
            coding: [0x71, (compression_id - VARIANT_ZERO_ID) as u8, 0x00, 0x00],
        },
        colorimetry,
        components: PictureComponents::LumaAndChroma {
            depth,
            subsampling: ChromaSubsampling::of_chroma_format(chroma_format),
        },
        scan: interlaced_unless(header[SCAN_AT] & INTERLACED == 0),
        coding: PictureCoding::Vc3 {
            raster: match compression_id {
                FIRST_RESOLUTION_INDEPENDENT_ID.. => Vc3Raster::ResolutionIndependent,
                _ => Vc3Raster::HighDefinition,
            },
        },
    })
}

// the bytes an edit unit has of one coded picture
fn stored_picture(codec: VideoCodec, picture: &[u8]) -> Option<Cow<'_, [u8]>> {
    match codec {
        VideoCodec::Jpeg2000 => {
            // a JP2 file can have more boxes behind its codestream
            let end = jpeg2000_frame_length(picture)
                .ok()?
                .unwrap_or(picture.len());
            codestream_of(&picture[..end]).map(Cow::Borrowed)
        }
        VideoCodec::ProRes { .. } if !has_prores_frame_header(picture) => {
            Some(Cow::Owned(prores_frame_with_header(picture.to_vec())))
        }
        _ => Some(Cow::Borrowed(picture)),
    }
}

// the long gop labels of iso/iec 13818-2's profile and level byte
fn mpeg2_coding(profile_and_level: u32) -> [u8; 4] {
    match profile_and_level {
        0x48 => [0x01, 0x01, 0x11, 0x00],
        0x85 => [0x01, 0x02, 0x03, 0x00],
        0x44 => [0x01, 0x03, 0x03, 0x00],
        0x82 => [0x01, 0x04, 0x03, 0x00],
        0x46 => [0x01, 0x05, 0x03, 0x00],
        // mpeg compression with no profile named
        _ => [0x01, 0x00, 0x00, 0x00],
    }
}

// smpte st 381-3's label for each h.264 profile_idc
fn avc_coding(profile_idc: u8) -> [u8; 4] {
    let profile = match profile_idc {
        66 => 0x11,
        77 => 0x20,
        88 => 0x30,
        110 => 0x50,
        122 => 0x60,
        244 => 0x70,
        _ => 0x40,
    };
    [0x01, 0x31, profile, 0x01]
}

fn file_identity() -> FileIdentity {
    let mut material_number = [0; 16];
    for half in material_number.as_chunks_mut::<8>().0 {
        *half = random_number().to_be_bytes();
    }
    let unix_seconds = crate::clock::UnixEpochClock.now_ns() / 1_000_000_000;
    let (year, month, day, hour, minute, second) = crate::xmlutil::civil(unix_seconds);
    let [year_high, year_low] = (year as u16).to_be_bytes();
    FileIdentity {
        material_number,
        created: [
            year_high,
            year_low,
            month as u8,
            day as u8,
            hour as u8,
            minute as u8,
            second as u8,
            0,
        ],
    }
}

// std seeds each hasher from the operating system's random numbers
fn random_number() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    std::collections::hash_map::RandomState::new()
        .build_hasher()
        .finish()
}

const AES3_SAMPLE_BYTES: usize = 3;
const SOUND_MAPPINGS: [(&str, SoundMapping); 2] =
    [("wave", SoundMapping::Wave), ("aes3", SoundMapping::Aes3)];

static MXFMUX_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "sound-mapping",
        PropKind::Str,
        "how PCM sound is stored, SMPTE ST 382: wave (Broadcast Wave), or aes3 for samples of 16 or 24 bits",
    )
    .with_default("wave"),
    PropertySpec::new(
        "d-10",
        PropKind::Bool,
        "write a D-10 (IMX) file, SMPTE ST 386: 720x608 or 720x512 MPEG-2 I-pictures at 50, 40 or 30 Mb/s and one track of 48 kHz sound",
    )
    .with_default("false"),
    LIVE_MUX_LATENCY_PROPERTY,
];

impl MultiInputElement for MxfMux {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn input_domains(&self) -> DomainSet {
        DomainSet::only(MemoryDomainKind::System)
    }

    fn input_count(&self) -> usize {
        self.formats.len()
    }

    // the essence comes from an input's caps, so any pad name takes the next slot
    fn input_pad_index(
        &self,
        _request: &g2g_core::runtime::PadRequest,
        ordinal: usize,
    ) -> Option<usize> {
        (ordinal < self.formats.len()).then_some(ordinal)
    }

    fn intercept_caps(&self, _input: usize, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        InputFormat::of(upstream_caps)
            .map(|_| upstream_caps.clone())
            .ok_or(G2gError::CapsMismatch)
    }

    fn caps_constraint_as_input(&self, _input: usize) -> CapsConstraint<'_> {
        CapsConstraint::AcceptsAny
    }

    fn caps_constraint_for_output(&self) -> Result<CapsConstraint<'_>, G2gError> {
        Ok(CapsConstraint::Produces(CapsSet::one(
            Self::output_caps_value(),
        )))
    }

    fn configure_pipeline(
        &mut self,
        input: usize,
        absolute_caps: &Caps,
    ) -> Result<ConfigureOutcome, G2gError> {
        let muxer = short_type_name::<Self>();
        let mut format =
            InputFormat::of(absolute_caps).ok_or_else(|| refused_input(muxer, absolute_caps))?;
        let refused = |reason| Err(refused_input_because(muxer, absolute_caps, reason));
        let is_fixed = self.writer.is_some() || self.has_started(input);
        if is_fixed && self.formats[input] != Some(format) {
            return refused("the header is written for the format the stream started with");
        }
        let is_picture = |format: &InputFormat| matches!(format, InputFormat::Picture(_));
        let other_picture = self
            .formats
            .iter()
            .enumerate()
            .any(|(other, known)| other != input && known.as_ref().is_some_and(is_picture));
        if is_picture(&format) && other_picture {
            return refused("the file has one picture track");
        }
        if let InputFormat::Sound(sound) = &mut format {
            if self.pcm_mapping == SoundMapping::Aes3 && sound.sample_bytes > AES3_SAMPLE_BYTES {
                return refused("an AES3 sample has at most 24 bits");
            }
            if sound.mapping == SoundMapping::Wave {
                sound.mapping = self.pcm_mapping;
            }
        }
        self.formats[input] = Some(format);
        if let (Some(Route::Sound(sound)), InputFormat::Sound(essence)) =
            (self.routes.get(input), format)
        {
            self.sounds[*sound].essence = essence;
        }
        Ok(ConfigureOutcome::Accepted)
    }

    fn output_caps(&self) -> Result<Caps, G2gError> {
        Ok(Self::output_caps_value())
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "MXF muxer",
            "Codec/Muxer",
            "Muxes H.264, MPEG-2, JPEG 2000, ProRes or VC-3 video and PCM or A-law audio into an OP1a MXF file",
            crate::AARON_BOXER,
        )
    }

    fn configure_liveness(&mut self, live: bool) {
        self.deadline.configure_liveness(live);
    }

    fn tick_interval_ns(&self) -> Option<u64> {
        self.deadline.tick_interval_ns()
    }

    fn properties(&self) -> &'static [PropertySpec] {
        MXFMUX_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            // an input's format has it from the moment its caps are known
            "sound-mapping" if self.formats.iter().any(Option::is_some) => Err(PropError::ReadOnly),
            "sound-mapping" => {
                let name = value.as_str().ok_or(PropError::Type)?;
                let known = SOUND_MAPPINGS.iter().find(|(known, _)| *known == name);
                self.pcm_mapping = known.ok_or(PropError::Value)?.1;
                Ok(())
            }
            "d-10" if self.writer.is_some() => Err(PropError::ReadOnly),
            "d-10" => {
                self.d10 = value.as_bool().ok_or(PropError::Type)?;
                Ok(())
            }
            _ => self.deadline.set_property(name, value),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "sound-mapping" => SOUND_MAPPINGS
                .iter()
                .find(|(_, mapping)| *mapping == self.pcm_mapping)
                .map(|(name, _)| PropValue::Str((*name).into())),
            "d-10" => Some(PropValue::Bool(self.d10)),
            _ => self.deadline.get_property(name),
        }
    }

    fn process<'a>(
        &'a mut self,
        input: usize,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            let now_ns = wall_clock_ns();
            match packet {
                PipelinePacket::DataFrame(mut frame) => {
                    self.route_inputs()?;
                    let timeline = &mut self.timelines[input];
                    if timeline.is_ahead_of_later_segment(&frame.timing) {
                        return Ok(());
                    }
                    timeline.move_to_first_segment(&mut frame.timing);
                    self.deadline.note_arrival(input, &frame, now_ns);
                    self.accept(input, frame)?;
                }
                PipelinePacket::Eos => {
                    self.route_inputs()?;
                    self.end_input(input)?;
                }
                PipelinePacket::Tick => {}
                PipelinePacket::Segment(segment) => {
                    self.timelines[input].note_segment(segment);
                    return Ok(());
                }
                PipelinePacket::CapsChanged(_) | PipelinePacket::Tags { .. } => return Ok(()),
                other => {
                    out.push(other).await?;
                    return Ok(());
                }
            }
            self.write_ready_units(now_ns, out).await?;
            if !self.finished && !self.routes.is_empty() && self.all_ended() {
                self.finish(out).await?;
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2g_core::AudioFormat;

    const RATE: u32 = 48_000;
    const MS_NS: u64 = 1_000_000;
    const START_NS: u64 = 1_000 * MS_NS;

    fn track() -> SoundTrack {
        SoundTrack::new(
            0,
            SoundEssence::new(AudioFormat::PcmS16Le, 1, RATE).unwrap(),
        )
    }

    fn place(sound: &mut SoundTrack, bytes: &[u8], pts_ns: u64) {
        sound.place(
            bytes,
            Some(pts_ns),
            START_NS.into(),
            MAX_JUMP_BESIDE_PICTURE_NS,
        );
    }

    fn ten_ms_of(sample: u8) -> Vec<u8> {
        alloc::vec![sample; 960]
    }

    #[test]
    fn sound_starts_where_its_timestamp_says() {
        let mut late = track();
        place(&mut late, &ten_ms_of(1), START_NS + 5 * MS_NS);
        assert_eq!(late.take(240), alloc::vec![0; 480]);
        assert_eq!(late.take(480), ten_ms_of(1));

        let mut early = track();
        place(&mut early, &ten_ms_of(1), START_NS - 15 * MS_NS);
        assert_eq!(early.pending_samples, 0);
        place(&mut early, &ten_ms_of(2), START_NS - 5 * MS_NS);
        assert_eq!(early.pending_samples, 240);
        place(&mut early, &ten_ms_of(3), START_NS + 5 * MS_NS);
        assert_eq!(early.take(240), alloc::vec![2; 480]);
        assert_eq!(early.take(480), ten_ms_of(3));
    }

    #[test]
    fn the_silence_of_alaw_decodes_to_zero() {
        let mut sound = SoundTrack::new(0, SoundEssence::new(AudioFormat::Alaw, 1, 8_000).unwrap());
        place(&mut sound, &[1; 80], START_NS + 5 * MS_NS);
        assert_eq!(sound.take(40), [0xd5; 40]);
        assert_eq!(sound.take(120)[80..], [0xd5; 40]);
    }

    #[test]
    fn a_long_gap_is_filled_and_a_short_one_is_closed() {
        let mut sound = track();
        place(&mut sound, &ten_ms_of(1), START_NS);
        place(&mut sound, &ten_ms_of(2), START_NS + 30 * MS_NS);
        assert_eq!(sound.pending_samples, 960);
        place(&mut sound, &ten_ms_of(3), START_NS + 100 * MS_NS);
        assert_eq!(sound.pending_samples, 4800 + 480);

        // samples that come after silence was written for them are dropped
        let mut stalled = track();
        assert_eq!(stalled.take(4800).len(), 9600);
        place(&mut stalled, &ten_ms_of(1), START_NS);
        assert_eq!(stalled.pending_samples, 0);
        place(&mut stalled, &ten_ms_of(2), START_NS + 100 * MS_NS);
        assert_eq!(stalled.pending_samples, 480);
    }

    #[test]
    fn a_long_gap_is_a_count_and_a_longer_jump_is_closed() {
        const RATE_PER_HOUR: u64 = RATE as u64 * 3600;
        let mut sound = track();
        place(&mut sound, &ten_ms_of(1), START_NS);
        place(&mut sound, &ten_ms_of(2), START_NS + 12 * HOUR_NS);
        assert_eq!(sound.pending_samples, 12 * RATE_PER_HOUR + 480);
        let held_bytes: usize = sound
            .runs
            .iter()
            .map(|run| match run {
                SoundRun::Silence(_) => 0,
                SoundRun::Samples(bytes) => bytes.len(),
            })
            .sum();
        assert_eq!(held_bytes, 2 * 960);

        // one bad timestamp, then the good ones go on
        let mut jumping = track();
        for (sample, pts_ns) in [
            (1, START_NS),
            (2, START_NS + 72 * HOUR_NS),
            (3, START_NS + 20 * MS_NS),
        ] {
            place(&mut jumping, &ten_ms_of(sample), pts_ns);
        }
        assert_eq!(jumping.pending_samples, 3 * 480);
        let expected = [ten_ms_of(1), ten_ms_of(2), ten_ms_of(3)].concat();
        assert_eq!(jumping.take(3 * 480), expected);
    }

    #[test]
    fn a_cinema_codestream_has_its_label_and_its_xyz_layout() {
        // asdcplib's JP2KEssenceCompression_2K label and pixel layout for digital cinema
        let image = include_bytes!("../tests/fixtures/jpeg2000_cinema.j2k");
        let picture = jpeg2000_picture(image, Colorimetry::UNKNOWN).unwrap();
        assert_eq!(picture.coding_label.version, 0x09);
        assert_eq!(picture.coding_label.coding, [0x03, 0x01, 0x01, 0x03]);
        let PictureComponents::PixelLayout(layout) = picture.components else {
            panic!("cinema pictures are no luma and chroma");
        };
        assert_eq!(layout, [0xd8, 12, 0xd9, 12, 0xda, 12]);
    }
}
