// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Multi-file source (`multifilesrc`). Reads a sequence of files named from a
//! printf-style `location` pattern (e.g. `img%05d.jpg`), emitting each whole file
//! as one `DataFrame`, until a file in the sequence is missing. The g2g analog of
//! GStreamer's `multifilesrc`, the canonical front of an image-sequence decode:
//! `multifilesrc location=img%05d.jpg ! mjpegdec ! ...`.
//!
//! Each file is one independently-decodable unit, so every frame is marked a
//! keyframe. The output media type defaults to Motion-JPEG (the common case); a
//! `location` whose extension names a still-image format types the sequence
//! from it, and a different type can also be set at construction.
//!
//! With a `framerate` the source is gst's `imagesequencesrc`: the same file
//! walk, but the output rate is stated and each file is stamped on that grid,
//! so a sequence of stills plays as a clip and seeks by time. Without one the
//! files carry no timing, which is `multifilesrc`.
//!
//! A `list` names the files instead of the pattern: a text file holding one
//! path a line, read in order, which takes sequences whose names skip numbers
//! or follow no pattern at all.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use std::fs::File;
use std::io::Read;
use std::path::PathBuf;

use g2g_core::caps::framerate_q16_from_fraction;
use g2g_core::frame::Frame;
use g2g_core::runtime::{
    eos_then_wait_for_seek, flushing_only, SeekController, SeekFormat, SourceLoop,
};
use g2g_core::{
    Caps, CapsConstraint, CapsSet, ConfigureOutcome, ElementMetadata, FrameTiming, G2gError,
    OutputSink, PipelinePacket, PropError, PropKind, PropValue, PropertySpec, Rate, Segment,
    VideoCodec,
};

use crate::filesink::{io_err, path_io_err};
use g2g_core::log::short_type_name;

/// # Example
///
/// ```no_run
/// use g2g_plugins::multifilesrc::MultiFileSrc;
///
/// // multifilesrc location=img%05d.jpg ! mjpegdec ! ...
/// let src = MultiFileSrc::new("img%05d.jpg");
/// ```
#[derive(Debug)]
pub struct MultiFileSrc {
    location: String,
    // read in place of `location`'s pattern when set
    files: Option<Vec<PathBuf>>,
    // the `list` property's value, kept for get_property
    list: String,
    caps: Caps,
    start_index: i64,
    stop_index: i64,
    loop_seq: bool,
    /// gst `imagesequencesrc`'s output rate. `None` (a plain `multifilesrc`)
    /// leaves the files unstamped.
    framerate: Option<(u32, u32)>,
    configured: bool,
    seek: Option<SeekController>,
}

impl MultiFileSrc {
    /// A launch-registry `multifilesrc` defaulting to a Motion-JPEG sequence. The
    /// geometry is a fixable `Range` placeholder (never `Any`, which cannot
    /// fixate); the real per-image dimensions arrive from the decoder downstream.
    pub fn new(location: impl Into<String>) -> Self {
        let mut src = Self {
            location: location.into(),
            files: None,
            list: String::new(),
            caps: crate::typefind::elementary_video_caps(VideoCodec::Mjpeg),
            start_index: 0,
            // -1 means "until the first missing file".
            stop_index: -1,
            loop_seq: false,
            framerate: None,
            configured: false,
            seek: None,
        };
        src.type_from_location();
        src
    }

    /// A source reading `files` in order, typed from the first one's extension.
    pub fn from_files(files: Vec<PathBuf>) -> Self {
        let mut src = Self::new("");
        src.set_files(files);
        src
    }

    fn set_files(&mut self, files: Vec<PathBuf>) {
        if let Some(caps @ Caps::CompressedVideo { .. }) = files
            .first()
            .and_then(|first| crate::filesrc::caps_from_extension(first))
        {
            self.caps = caps;
        }
        self.files = Some(files);
    }

    // the file of frame `frame` counted from the first, `None` past the last
    fn frame_path(&self, frame: u64) -> Option<PathBuf> {
        if let Some(files) = &self.files {
            return files.get(usize::try_from(frame).ok()?).cloned();
        }
        let index = self.start_index.checked_add(i64::try_from(frame).ok()?)?;
        if self.stop_index >= 0 && index > self.stop_index {
            return None;
        }
        // a gap ends a pattern's sequence
        let path = PathBuf::from(crate::multifilesink::expand(&self.location, index as u64));
        path.exists().then_some(path)
    }

    fn frame_count(&self) -> Option<u64> {
        match &self.files {
            Some(files) => u64::try_from(files.len()).ok(),
            None if self.stop_index >= 0 => {
                u64::try_from(self.stop_index - self.start_index + 1).ok()
            }
            None => None,
        }
    }

    fn period_ns(&self) -> u64 {
        self.rate_q16()
            .map_or(0, crate::compositor::frame_period_ns)
    }

    /// Set the sequence's media type (e.g. a raw byte stream) explicitly.
    pub fn with_caps(mut self, caps: Caps) -> Self {
        self.caps = caps;
        self
    }

    /// State the output framerate and stamp each file on that grid, which is
    /// what `imagesequencesrc` does.
    pub fn with_framerate(mut self, numerator: u32, denominator: u32) -> Self {
        if denominator > 0 {
            self.framerate = Some((numerator, denominator));
        }
        self
    }

    /// The stated rate in the Q16 fixed-point fps `Rate` carries, `None` when
    /// the files are unstamped.
    fn rate_q16(&self) -> Option<u32> {
        let (numerator, denominator) = self.framerate?;
        framerate_q16_from_fraction(numerator, denominator)
    }

    /// The declared output caps: the sequence's media type, at the stated rate
    /// when there is one.
    fn output_caps(&self) -> Caps {
        let Some(rate_q16) = self.rate_q16() else {
            return self.caps.clone();
        };
        let mut caps = self.caps.clone();
        if let Caps::CompressedVideo { framerate, .. } = &mut caps {
            *framerate = Rate::Fixed(rate_q16);
        }
        caps
    }

    /// Type the sequence from the `location` pattern's extension, so
    /// `img%05d.png` is a PNG sequence without a caps argument. Leaves the
    /// current type alone for a pattern with no still-image extension.
    fn type_from_location(&mut self) {
        if let Some(caps @ Caps::CompressedVideo { .. }) =
            crate::filesrc::caps_from_extension(std::path::Path::new(&self.location))
        {
            self.caps = caps;
        }
    }
}

impl SourceLoop for MultiFileSrc {
    type RunFuture<'a>
        = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>
    where
        Self: 'a;

    type CapsFuture<'a>
        = core::future::Ready<Result<Caps, G2gError>>
    where
        Self: 'a;

    fn intercept_caps<'a>(&'a mut self) -> Self::CapsFuture<'a> {
        core::future::ready(Ok(self.output_caps()))
    }

    fn caps_constraint<'a>(
        &'a mut self,
    ) -> impl Future<Output = Result<CapsConstraint<'a>, G2gError>> + 'a {
        core::future::ready(Ok(CapsConstraint::Produces(CapsSet::one(
            self.output_caps(),
        ))))
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    fn configured_output_caps(&self) -> Option<Caps> {
        Some(self.output_caps())
    }

    fn query_duration(&self) -> Option<u64> {
        self.rate_q16()?;
        self.frame_count()?.checked_mul(self.period_ns())
    }

    fn seek_format(&self) -> Option<SeekFormat> {
        self.framerate.map(|_| SeekFormat::Time)
    }

    fn set_seek(&mut self, controller: SeekController) {
        self.seek = Some(controller);
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            if !self.configured {
                return Err(G2gError::NotConfigured);
            }
            let period_ns = self.period_ns();
            let mut sequence = 0u64;
            let mut frame = 0u64;
            // stamps keep counting through a loop, and a seek sets them
            let mut stamp_frame = 0u64;
            loop {
                if let Some(seek) = self
                    .seek
                    .as_ref()
                    .and_then(|controller| controller.take_seek(flushing_only))
                {
                    out.push(PipelinePacket::Flush).await?;
                    let mut segment = Segment::for_flush_seek(&seek, self.query_duration());
                    frame = segment.start / period_ns;
                    stamp_frame = frame;
                    // sinks drop a frame that starts before the segment, and the frame showing at the target starts at or before it
                    segment.start = frame * period_ns;
                    segment.position = segment.start;
                    out.push(PipelinePacket::Segment(segment)).await?;
                    continue;
                }
                let Some(path) = self.frame_path(frame) else {
                    if self.loop_seq && sequence > 0 {
                        frame = 0;
                        continue;
                    }
                    if !eos_then_wait_for_seek(self.seek.as_ref(), out).await? {
                        return Ok(sequence);
                    }
                    continue;
                };
                let mut file = File::open(&path)
                    .map_err(|e| path_io_err(short_type_name::<Self>(), "open", &path, e))?;
                let mut buf = Vec::new();
                file.read_to_end(&mut buf).map_err(io_err)?;
                let pts_ns = stamp_frame.saturating_mul(period_ns);
                let data = Frame::from_system_bytes(
                    buf,
                    FrameTiming {
                        pts_ns,
                        dts_ns: pts_ns,
                        duration_ns: period_ns,
                        keyframe: true,
                        ..FrameTiming::default()
                    },
                    sequence,
                );
                sequence += 1;
                frame += 1;
                stamp_frame += 1;
                out.push(PipelinePacket::DataFrame(data)).await?;
            }
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        MULTIFILESRC_PROPS
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Multi-file source",
            "Source/File",
            "Reads a sequence of files",
            crate::AARON_BOXER,
        )
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "location" => {
                self.location = value.as_str().ok_or(PropError::Type)?.into();
                self.type_from_location();
            }
            "list" => {
                let list = value.as_str().ok_or(PropError::Type)?;
                let names = std::fs::read_to_string(list).map_err(|_| PropError::Value)?;
                self.set_files(
                    names
                        .lines()
                        .filter(|name| !name.is_empty())
                        .map(PathBuf::from)
                        .collect(),
                );
                self.list = list.into();
            }
            "start-index" => self.start_index = value.as_int().ok_or(PropError::Type)?,
            "stop-index" => self.stop_index = value.as_int().ok_or(PropError::Type)?,
            "loop" => self.loop_seq = value.as_bool().ok_or(PropError::Type)?,
            "framerate" => {
                let (numerator, denominator) = value.as_fraction().ok_or(PropError::Type)?;
                if numerator <= 0 || denominator <= 0 {
                    return Err(PropError::Value);
                }
                self.framerate = Some((numerator as u32, denominator as u32));
            }
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "location" => Some(PropValue::Str(self.location.clone())),
            "list" => Some(PropValue::Str(self.list.clone())),
            "start-index" => Some(PropValue::Int(self.start_index)),
            "stop-index" => Some(PropValue::Int(self.stop_index)),
            "loop" => Some(PropValue::Bool(self.loop_seq)),
            "framerate" => {
                let (numerator, denominator) = self.framerate.unwrap_or((0, 1));
                Some(PropValue::Fraction(numerator as i32, denominator as i32))
            }
            _ => None,
        }
    }
}

static MULTIFILESRC_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "location",
        PropKind::Str,
        "printf-style file pattern, e.g. img%05d.jpg",
    ),
    PropertySpec::new(
        "list",
        PropKind::Str,
        "text file naming one frame file a line, read in place of location",
    ),
    PropertySpec::new("start-index", PropKind::Int, "first index to read"),
    PropertySpec::new(
        "stop-index",
        PropKind::Int,
        "last index (-1 = until a file is missing)",
    ),
    PropertySpec::new("loop", PropKind::Bool, "restart the sequence at the end"),
    PropertySpec::new(
        "framerate",
        PropKind::Fraction,
        "output framerate, stamping each file on that grid (0/1 = unstamped)",
    ),
];

#[cfg(test)]
mod tests {
    use super::*;

    struct CollectSink {
        frames: alloc::vec::Vec<alloc::vec::Vec<u8>>,
        pts_ns: alloc::vec::Vec<u64>,
        segment_starts: alloc::vec::Vec<u64>,
        eos: bool,
    }

    impl CollectSink {
        fn new() -> Self {
            Self {
                frames: alloc::vec::Vec::new(),
                pts_ns: alloc::vec::Vec::new(),
                segment_starts: alloc::vec::Vec::new(),
                eos: false,
            }
        }
    }
    impl OutputSink for CollectSink {
        fn poll_push(
            &mut self,
            _cx: &mut core::task::Context<'_>,
            packet_slot: &mut Option<PipelinePacket>,
        ) -> core::task::Poll<Result<g2g_core::PushOutcome, G2gError>> {
            let packet = packet_slot.take().expect("poll_push without a packet");

            match packet {
                PipelinePacket::DataFrame(f) => {
                    if let Some(s) = f.domain.as_system_slice() {
                        self.frames.push(s.to_vec());
                    }
                    self.pts_ns.push(f.timing.pts_ns);
                }
                PipelinePacket::Segment(segment) => self.segment_starts.push(segment.start),
                PipelinePacket::Eos => self.eos = true,
                _ => {}
            }
            core::task::Poll::Ready(Ok(g2g_core::PushOutcome::Accepted))
        }
    }

    #[tokio::test]
    async fn reads_sequence_until_gap() {
        let dir = std::env::temp_dir();
        let pat = dir
            .join("g2g_mfsrc_%02d.bin")
            .to_string_lossy()
            .into_owned();
        std::fs::write(crate::multifilesink::expand(&pat, 0), b"one").unwrap();
        std::fs::write(crate::multifilesink::expand(&pat, 1), b"two").unwrap();
        // index 2 is missing -> the sequence ends after two frames.
        let _ = std::fs::remove_file(crate::multifilesink::expand(&pat, 2));

        let mut src = MultiFileSrc::new(&pat);
        src.configure_pipeline(&src.caps.clone()).unwrap();
        let mut out = CollectSink::new();
        let n = src.run(&mut out).await.unwrap();
        assert_eq!(n, 2);
        assert_eq!(out.frames, alloc::vec![b"one".to_vec(), b"two".to_vec()]);
        assert!(out.eos);
        let _ = std::fs::remove_file(crate::multifilesink::expand(&pat, 0));
        let _ = std::fs::remove_file(crate::multifilesink::expand(&pat, 1));
    }

    #[tokio::test]
    async fn a_list_reads_its_files_in_order_and_a_seek_starts_at_the_frame_showing() {
        let dir = std::env::temp_dir().join("g2g_mfsrc_list");
        std::fs::create_dir_all(&dir).unwrap();
        let names = ["c.bin", "a.bin", "b.bin"];
        for name in names {
            std::fs::write(dir.join(name), name).unwrap();
        }
        let list = dir.join("frames.txt");
        let lines: alloc::vec::Vec<String> = names
            .iter()
            .map(|name| dir.join(name).to_string_lossy().into_owned())
            .collect();
        std::fs::write(&list, lines.join("\n")).unwrap();

        let mut src = MultiFileSrc::new("").with_framerate(24, 1);
        src.set_property("list", PropValue::Str(list.to_string_lossy().into_owned()))
            .unwrap();
        let period_ns = src.period_ns();
        assert_eq!(src.query_duration(), Some(3 * period_ns));
        let controller = SeekController::new();
        src.set_seek(controller.clone());
        controller.seek(g2g_core::Seek::flush_to(2 * period_ns + period_ns / 2));
        src.configure_pipeline(&src.caps.clone()).unwrap();
        let mut out = CollectSink::new();
        src.run(&mut out).await.unwrap();

        assert_eq!(out.segment_starts, alloc::vec![2 * period_ns]);
        assert_eq!(out.frames, alloc::vec![b"b.bin".to_vec()]);
        assert_eq!(out.pts_ns, alloc::vec![2 * period_ns]);
        assert!(out.eos);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
