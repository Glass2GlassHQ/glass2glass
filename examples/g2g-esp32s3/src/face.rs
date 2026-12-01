// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
// SPDX-License-Identifier: MPL-2.0

use core::mem::MaybeUninit;

use esp_println::println;
use g2g_core::error::G2gError;
use g2g_core::rtp::DetectionBox;
use g2g_core::{TensorDType, TensorLayout, TensorShape};
use g2g_mcu::{TensorFormat, TensorModel};

use crate::person::{IMAGE_BYTES, SIDE};
use crate::tflm::{self, Aligned, TflmModel};

pub const ARENA_BYTES: usize = 512 * 1024;
const FACE_GRID: usize = 8;
const FACE_SAMPLES: usize = FACE_GRID * FACE_GRID;
const REFRESH_AFTER: u8 = 5;
const STRIDES: [usize; 3] = [8, 16, 32];
const ANCHORS: usize = 12 * 12 + 6 * 6 + 3 * 3;
const VALUES: usize = 6;
const OUTPUT_BYTES: usize = ANCHORS * VALUES;
const INPUT_FORMAT: TensorFormat = TensorFormat {
    dtype: TensorDType::I8,
    shape: TensorShape::new([1, SIDE as u32, SIDE as u32, 1]),
    layout: TensorLayout::Nhwc,
};
const OUTPUT_FORMAT: TensorFormat = TensorFormat {
    dtype: TensorDType::I8,
    shape: TensorShape::new([1, ANCHORS as u32, VALUES as u32]),
    layout: TensorLayout::Nhwc,
};
const MODEL_BYTES: usize = include_bytes!("../models/yunet-gray96-int8.tflite").len();
static MODEL: Aligned<[u8; MODEL_BYTES]> =
    Aligned(*include_bytes!("../models/yunet-gray96-int8.tflite"));

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FaceBox {
    x: usize,
    y: usize,
    width: usize,
    height: usize,
    confidence: f32,
}

impl FaceBox {
    fn signature(self, pixels: &[u8; IMAGE_BYTES]) -> [u8; FACE_SAMPLES] {
        let coordinate = |origin: usize, extent: usize, sample: usize| {
            (origin + (2 * sample + 1) * extent / (2 * FACE_GRID)).min(SIDE - 2)
        };
        core::array::from_fn(|sample| {
            let x = coordinate(self.x, self.width, sample % FACE_GRID);
            let y = coordinate(self.y, self.height, sample / FACE_GRID);
            let top = y * SIDE + x;
            let bottom = top + SIDE;
            let sum = u16::from(pixels[top])
                + u16::from(pixels[top + 1])
                + u16::from(pixels[bottom])
                + u16::from(pixels[bottom + 1]);
            (sum / 4) as u8
        })
    }

    pub fn detection(self) -> Option<DetectionBox> {
        let edges = [self.x, self.y, self.x + self.width, self.y + self.height];
        DetectionBox::new(edges.map(|edge| edge as f32 / SIDE as f32), self.confidence)
    }
}

const PIXELATED_BLOCK_SIDE: usize = 8;
const PIXELATED_BLOCKS_PER_ROW: usize = SIDE / PIXELATED_BLOCK_SIDE;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PixelatedBlocks([bool; PIXELATED_BLOCKS_PER_ROW * PIXELATED_BLOCKS_PER_ROW]);

impl PixelatedBlocks {
    const NONE: Self = Self([false; PIXELATED_BLOCKS_PER_ROW * PIXELATED_BLOCKS_PER_ROW]);

    fn cover(&mut self, face: FaceBox) {
        let first_column = face.x / PIXELATED_BLOCK_SIDE;
        let last_column = (face.x + face.width - 1) / PIXELATED_BLOCK_SIDE;
        let first_row = face.y / PIXELATED_BLOCK_SIDE;
        let last_row = (face.y + face.height - 1) / PIXELATED_BLOCK_SIDE;
        for row in first_row..=last_row {
            for column in first_column..=last_column {
                self.0[row * PIXELATED_BLOCKS_PER_ROW + column] = true;
            }
        }
    }

    pub fn pixelate(&self, pixels: &mut [u8; IMAGE_BYTES]) {
        let covered = self.0.iter().enumerate().filter(|(_, &covered)| covered);
        for (block, _) in covered {
            let left = block % PIXELATED_BLOCKS_PER_ROW * PIXELATED_BLOCK_SIDE;
            let top = block / PIXELATED_BLOCKS_PER_ROW * PIXELATED_BLOCK_SIDE;
            let rows = || {
                (top..top + PIXELATED_BLOCK_SIDE)
                    .map(|row| row * SIDE + left..row * SIDE + left + PIXELATED_BLOCK_SIDE)
            };
            let sum: u32 = rows()
                .flat_map(|row| &pixels[row])
                .map(|&luma| u32::from(luma))
                .sum();
            let mean = (sum / (PIXELATED_BLOCK_SIDE * PIXELATED_BLOCK_SIDE) as u32) as u8;
            for row in rows() {
                pixels[row].fill(mean);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DetectedFaces {
    pub strongest: Option<FaceBox>,
    pub pixelated: PixelatedBlocks,
}

#[derive(Clone, Copy, Debug)]
struct TrackedFace {
    bounds: FaceBox,
    signature: [u8; FACE_SAMPLES],
    pixelated: PixelatedBlocks,
}

impl TrackedFace {
    fn is_still_in(&self, pixels: &[u8; IMAGE_BYTES]) -> bool {
        const MAX_EXPOSURE_SHIFT: i32 = 24;
        const CHANGED_SAMPLE_RESIDUAL: i32 = 20;
        const MAX_MEAN_RESIDUAL: i32 = 7;
        const MAX_CHANGED_SAMPLES: usize = FACE_GRID;
        let signature = self.bounds.signature(pixels);
        let deltas = signature
            .iter()
            .zip(&self.signature)
            .map(|(&current, &reference)| i32::from(current) - i32::from(reference));
        // Auto-exposure can move most luma samples together. Anchor the
        // signature to the last detector hit so gradual motion cannot drift.
        let exposure = deltas.clone().sum::<i32>() / FACE_SAMPLES as i32;
        if exposure.abs() > MAX_EXPOSURE_SHIFT {
            return false;
        }
        let mut difference = 0;
        let mut changed_samples = 0;
        for delta in deltas {
            let residual = (delta - exposure).abs();
            difference += residual;
            changed_samples += usize::from(residual > CHANGED_SAMPLE_RESIDUAL);
        }
        difference <= MAX_MEAN_RESIDUAL * FACE_SAMPLES as i32
            && changed_samples <= MAX_CHANGED_SAMPLES
    }
}

pub struct FaceDetector {
    model: TflmModel,
    input: [u8; IMAGE_BYTES],
    output: [u8; OUTPUT_BYTES],
    tracked: Option<TrackedFace>,
    frames_since_inference: u8,
}

impl FaceDetector {
    pub fn new(model: TflmModel) -> Self {
        Self {
            model,
            input: [0; IMAGE_BYTES],
            output: [0; OUTPUT_BYTES],
            tracked: None,
            frames_since_inference: 0,
        }
    }

    pub async fn track(&mut self, pixels: &[u8; IMAGE_BYTES]) -> Result<DetectedFaces, G2gError> {
        if let Some(previous) = self.tracked {
            if self.frames_since_inference < REFRESH_AFTER && previous.is_still_in(pixels) {
                self.frames_since_inference += 1;
                return Ok(DetectedFaces {
                    strongest: Some(previous.bounds),
                    pixelated: previous.pixelated,
                });
            }
        }

        // Input scale 1 and zero point -128. Convert from luma to the int8 bit pattern.
        for (quantized, &luma) in self.input.iter_mut().zip(pixels) {
            *quantized = luma ^ 0x80;
        }
        self.model.run(&self.input, &mut self.output).await?;
        self.frames_since_inference = 0;
        let detected = detect_faces(&self.output);
        self.tracked = detected.strongest.map(|bounds| TrackedFace {
            bounds,
            signature: bounds.signature(pixels),
            pixelated: detected.pixelated,
        });
        Ok(detected)
    }

    pub fn check(
        &mut self,
        foreground: &[u8; IMAGE_BYTES],
        background: &[u8; IMAGE_BYTES],
    ) -> bool {
        let start = esp_hal::time::Instant::now();
        let mut track = |pixels| {
            g2g_core::drive_ready(self.track(pixels))
                .and_then(Result::ok)
                .map(|faces| faces.strongest)
        };
        let initial = track(foreground);
        let elapsed = start.elapsed().as_millis();
        let stationary = matches!(initial, Some(Some(_))) && track(foreground) == initial;
        let cleared = track(background) == Some(None);
        let passed = stationary && cleared;
        let verdict = if passed { "OK" } else { "MISMATCH" };
        println!("{verdict} YuNet face tracking on reference images, inference {elapsed} ms");
        self.tracked = None;
        passed
    }
}

pub fn load(arena: &'static mut [MaybeUninit<u8>]) -> Result<TflmModel, G2gError> {
    tflm::load(
        "YuNet face detector",
        &MODEL.0,
        arena,
        INPUT_FORMAT,
        OUTPUT_FORMAT,
    )
}

const OUTPUT_SCALE: f32 = 0.020_428_138;
const OUTPUT_ZERO_POINT: f32 = -67.0;
const PROBABILITY_GAIN: f32 = 4.0;
const MIN_CONFIDENCE: f32 = 0.65;

fn detect_faces(output: &[u8; OUTPUT_BYTES]) -> DetectedFaces {
    // The conversion packs two probabilities scaled by four, then the four box coordinates.
    let decode = |byte: u8| (f32::from(byte as i8) - OUTPUT_ZERO_POINT) * OUTPUT_SCALE;
    let probability = |byte| (decode(byte) / PROBABILITY_GAIN).clamp(0.0, 1.0);
    let min_score = MIN_CONFIDENCE * MIN_CONFIDENCE;
    let mut best_score = min_score;
    let mut best = None;
    let mut pixelated = PixelatedBlocks::NONE;
    let mut cells = output.chunks_exact(VALUES);

    for stride in STRIDES {
        let grid = SIDE / stride;
        for (index, cell) in cells.by_ref().take(grid * grid).enumerate() {
            let score = probability(cell[0]) * probability(cell[1]);
            if score <= min_score {
                continue;
            }

            let stride = stride as f32;
            let cx = ((index % grid) as f32 + decode(cell[2])) * stride;
            let cy = ((index / grid) as f32 + decode(cell[3])) * stride;
            let half_width = 0.5 * libm::expf(decode(cell[4])) * stride;
            let half_height = 0.5 * libm::expf(decode(cell[5])) * stride;
            let x = (cx - half_width).clamp(0.0, SIDE as f32) as usize;
            let y = (cy - half_height).clamp(0.0, SIDE as f32) as usize;
            let right = libm::ceilf((cx + half_width).clamp(0.0, SIDE as f32)) as usize;
            let bottom = libm::ceilf((cy + half_height).clamp(0.0, SIDE as f32)) as usize;
            if right <= x || bottom <= y {
                continue;
            }
            let face = FaceBox {
                x,
                y,
                width: right - x,
                height: bottom - y,
                confidence: libm::sqrtf(score),
            };
            pixelated.cover(face);
            if score > best_score {
                best = Some(face);
                best_score = score;
            }
        }
    }
    DetectedFaces {
        strongest: best,
        pixelated,
    }
}
