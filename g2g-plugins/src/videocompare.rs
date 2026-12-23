// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;

use g2g_core::bus::{BusHandle, BusMessage};
use g2g_core::frame::Frame;
use g2g_core::log::{short_type_name, LogName};
use g2g_core::memory::{DomainSet, MemoryDomainKind};
use g2g_core::{
    Caps, CapsConstraint, CapsSet, ConfigureOutcome, Dim, ElementMetadata, G2gError,
    MultiInputElement, OutputSink, PipelinePacket, PropError, PropKind, PropValue, PropertySpec,
    RawVideoFormat,
};
use image::{ImageBuffer, Rgb, Rgba};
use image_hasher::{HashAlg, Hasher, HasherConfig, ImageHash};

use crate::pixel::frame_byte_size;
use crate::videofx::any_geometry;

const REFERENCE: usize = 0;

const FORMATS: [RawVideoFormat; 2] = [RawVideoFormat::Rgb8, RawVideoFormat::Rgba8];

const HASH_ALGORITHMS: [(&str, HashAlg); 5] = [
    ("mean", HashAlg::Mean),
    ("gradient", HashAlg::Gradient),
    ("vertgradient", HashAlg::VertGradient),
    ("doublegradient", HashAlg::DoubleGradient),
    ("blockhash", HashAlg::Blockhash),
];
const DEFAULT_HASH_ALGORITHM: (&str, HashAlg) = HASH_ALGORITHMS[4];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct InputGeometry {
    format: RawVideoFormat,
    width: u32,
    height: u32,
}

#[derive(Debug, Default)]
struct ComparedInput {
    // hashes of the frames after `shown`, oldest first
    upcoming: VecDeque<(u64, ImageHash)>,
    shown: Option<ImageHash>,
    newest_pts_ns: Option<u64>,
    ended: bool,
}

impl ComparedInput {
    fn has_reached(&self, pts_ns: u64) -> bool {
        self.ended || self.newest_pts_ns >= Some(pts_ns)
    }

    fn advance_to(&mut self, pts_ns: u64) {
        while let Some((_, hash)) = self.upcoming.pop_front_if(|(at_ns, _)| *at_ns <= pts_ns) {
            self.shown = Some(hash);
        }
    }
}

/// # Example
///
/// ```no_run
/// use g2g_plugins::videocompare::VideoCompare;
///
/// // the reference and one stream to look for in it
/// let compare = VideoCompare::new(2).with_max_distance(4.0);
/// ```
pub struct VideoCompare {
    hash_algorithm: &'static str,
    hasher: Hasher,
    max_distance: f64,
    geometry: Vec<Option<InputGeometry>>,
    reference_caps: Option<Caps>,
    // the reference's frames, segments and gaps
    waiting: VecDeque<PipelinePacket>,
    compared: Vec<ComparedInput>,
    bus: Option<BusHandle>,
    log_name: LogName,
}

impl core::fmt::Debug for VideoCompare {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("VideoCompare")
            .field("hash_algorithm", &self.hash_algorithm)
            .field("max_distance", &self.max_distance)
            .field("geometry", &self.geometry)
            .finish_non_exhaustive()
    }
}

fn hasher_for(algorithm: HashAlg) -> Hasher {
    HasherConfig::new().hash_alg(algorithm).to_hasher()
}

impl VideoCompare {
    pub fn new(inputs: usize) -> Self {
        let (hash_algorithm, algorithm) = DEFAULT_HASH_ALGORITHM;
        Self {
            hash_algorithm,
            hasher: hasher_for(algorithm),
            max_distance: 0.0,
            geometry: alloc::vec![None; inputs],
            reference_caps: None,
            waiting: VecDeque::new(),
            compared: (1..inputs).map(|_| ComparedInput::default()).collect(),
            bus: None,
            log_name: LogName::new(),
        }
    }

    pub fn with_max_distance(mut self, max_distance: f64) -> Self {
        self.max_distance = max_distance;
        self
    }

    fn hash(&self, input: usize, frame: &Frame) -> Result<ImageHash, G2gError> {
        let geometry = self.geometry[input].ok_or(G2gError::NotConfigured)?;
        let InputGeometry {
            format,
            width,
            height,
        } = geometry;
        let reference = self.geometry[REFERENCE].ok_or(G2gError::NotConfigured)?;
        if (width, height) != (reference.width, reference.height) {
            return Err(G2gError::CapsMismatch);
        }
        let pixels = frame
            .domain
            .require_system_slice(short_type_name::<Self>())?
            .get(..frame_byte_size(format, width, height))
            .ok_or(G2gError::CapsMismatch)?
            .to_vec();
        let hash = match format {
            RawVideoFormat::Rgb8 => ImageBuffer::<Rgb<u8>, _>::from_raw(width, height, pixels)
                .map(|image| self.hasher.hash_image(&image)),
            _ => ImageBuffer::<Rgba<u8>, _>::from_raw(width, height, pixels)
                .map(|image| self.hasher.hash_image(&image)),
        };
        hash.ok_or(G2gError::CapsMismatch)
    }

    fn compare(&mut self, reference: &Frame) -> Result<(), G2gError> {
        let pts_ns = reference.timing.pts_ns;
        for input in &mut self.compared {
            input.advance_to(pts_ns);
        }
        let shown: Option<Vec<&ImageHash>> = self
            .compared
            .iter()
            .map(|input| input.shown.as_ref())
            .collect();
        let (Some(bus), Some(shown)) = (&self.bus, shown) else {
            return Ok(());
        };
        let reference_hash = self.hash(REFERENCE, reference)?;
        let distances: Vec<f64> = shown
            .into_iter()
            .map(|hash| f64::from(reference_hash.dist(hash)))
            .collect();
        if distances
            .iter()
            .any(|&distance| distance <= self.max_distance)
        {
            bus.try_post(BusMessage::VideoCompare {
                element: self
                    .log_name
                    .instance()
                    .unwrap_or(short_type_name::<Self>())
                    .into(),
                pts_ns,
                distances,
            });
        }
        Ok(())
    }

    async fn release_compared(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        while let Some(packet) = self.waiting.pop_front_if(|packet| match packet {
            PipelinePacket::DataFrame(frame) => self
                .compared
                .iter()
                .all(|input| input.has_reached(frame.timing.pts_ns)),
            _ => true,
        }) {
            if let PipelinePacket::DataFrame(frame) = &packet {
                self.compare(frame)?;
            }
            out.push(packet).await?;
        }
        Ok(())
    }

    fn take_frame(&mut self, input: usize, frame: Frame) -> Result<(), G2gError> {
        if input == REFERENCE {
            self.waiting.push_back(PipelinePacket::DataFrame(frame));
            return Ok(());
        }
        let hash = self.hash(input, &frame)?;
        let compared = &mut self.compared[input - 1];
        compared.newest_pts_ns = Some(frame.timing.pts_ns);
        compared.upcoming.push_back((frame.timing.pts_ns, hash));
        Ok(())
    }
}

impl MultiInputElement for VideoCompare {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Image comparison",
            "Filter/Video",
            "Compare similarity of video frames",
            crate::AARON_BOXER,
        )
    }

    fn input_count(&self) -> usize {
        self.geometry.len()
    }

    fn input_pts_ordered(&self) -> bool {
        true
    }

    fn input_domains(&self) -> DomainSet {
        DomainSet::only(MemoryDomainKind::System)
    }

    fn output_follows_input(&self) -> Option<usize> {
        Some(REFERENCE)
    }

    fn set_bus(&mut self, bus: BusHandle) {
        self.bus = Some(bus);
    }

    fn set_instance_name(&mut self, name: String) {
        self.log_name.set_instance(name);
    }

    fn intercept_caps(&self, _input: usize, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        FORMATS
            .into_iter()
            .find_map(|format| upstream_caps.intersect(&any_geometry(format)).ok())
            .ok_or(G2gError::CapsMismatch)
    }

    fn caps_constraint_as_input(&self, _input: usize) -> CapsConstraint<'_> {
        CapsConstraint::Accepts(CapsSet::from_alternatives(
            FORMATS.map(any_geometry).to_vec(),
        ))
    }

    fn configure_pipeline(
        &mut self,
        input: usize,
        absolute_caps: &Caps,
    ) -> Result<ConfigureOutcome, G2gError> {
        let Caps::RawVideo {
            format: format @ (RawVideoFormat::Rgb8 | RawVideoFormat::Rgba8),
            width: Dim::Fixed(width @ 1..),
            height: Dim::Fixed(height @ 1..),
            ..
        } = absolute_caps
        else {
            return Err(G2gError::CapsMismatch);
        };
        self.geometry[input] = Some(InputGeometry {
            format: *format,
            width: *width,
            height: *height,
        });
        if input == REFERENCE {
            self.reference_caps = Some(absolute_caps.clone());
        }
        Ok(ConfigureOutcome::Accepted)
    }

    fn output_caps(&self) -> Result<Caps, G2gError> {
        self.reference_caps.clone().ok_or(G2gError::NotConfigured)
    }

    fn process<'a>(
        &'a mut self,
        input: usize,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    self.take_frame(input, frame)?;
                    self.release_compared(out).await?;
                }
                PipelinePacket::Eos if input != REFERENCE => {
                    self.compared[input - 1].ended = true;
                    self.release_compared(out).await?;
                }
                PipelinePacket::CapsChanged(caps) => {
                    self.configure_pipeline(input, &caps)?;
                    if input == REFERENCE {
                        out.push(PipelinePacket::CapsChanged(caps)).await?;
                    }
                }
                PipelinePacket::Flush if input == REFERENCE => {
                    self.waiting.clear();
                    out.push(PipelinePacket::Flush).await?;
                }
                PipelinePacket::Flush => self.compared[input - 1] = ComparedInput::default(),
                PipelinePacket::Segment(_) | PipelinePacket::Gap { .. } if input == REFERENCE => {
                    self.waiting.push_back(packet);
                    self.release_compared(out).await?;
                }
                // no new picture comes before the end of the gap
                PipelinePacket::Gap {
                    pts_ns,
                    duration_ns,
                } => {
                    let compared = &mut self.compared[input - 1];
                    let last_ns = pts_ns.saturating_add(duration_ns).saturating_sub(1);
                    compared.newest_pts_ns = compared.newest_pts_ns.max(Some(last_ns));
                    self.release_compared(out).await?;
                }
                tags @ PipelinePacket::Tags { .. } if input == REFERENCE => {
                    out.push(tags).await?;
                }
                // the runner merges the per-input end-of-stream
                _ => {}
            }
            Ok(())
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        VIDEOCOMPARE_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "hash-algo" => {
                let requested = value.as_str().ok_or(PropError::Type)?;
                let (hash_algorithm, algorithm) = HASH_ALGORITHMS
                    .into_iter()
                    .find(|(name, _)| *name == requested)
                    .ok_or(PropError::Value)?;
                self.hash_algorithm = hash_algorithm;
                self.hasher = hasher_for(algorithm);
            }
            "max-dist-threshold" => {
                let distance = value.as_double().ok_or(PropError::Type)?;
                if distance.is_nan() || distance < 0.0 {
                    return Err(PropError::Value);
                }
                self.max_distance = distance;
            }
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "hash-algo" => Some(PropValue::Str(self.hash_algorithm.into())),
            "max-dist-threshold" => Some(PropValue::Double(self.max_distance)),
            _ => None,
        }
    }
}

static VIDEOCOMPARE_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "hash-algo",
        PropKind::Str,
        "perceptual hash the pictures are compared by",
    )
    .with_enum_values("mean | gradient | vertgradient | doublegradient | blockhash")
    .with_default("blockhash"),
    PropertySpec::new(
        "max-dist-threshold",
        PropKind::Double,
        "largest number of differing hash bits that posts a message",
    )
    .with_default("0"),
];
