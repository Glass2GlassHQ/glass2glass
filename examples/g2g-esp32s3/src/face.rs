// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
// SPDX-License-Identifier: MPL-2.0

use core::mem::MaybeUninit;

use esp_println::println;
use g2g_core::error::G2gError;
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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FaceBox {
    x: usize,
    y: usize,
    width: usize,
    height: usize,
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

    pub fn draw(self, pixels: &mut [u8; IMAGE_BYTES]) {
        let right = (self.x + self.width).min(SIDE) - 1;
        let bottom = (self.y + self.height).min(SIDE) - 1;
        for y in self.y..=bottom {
            let row = &mut pixels[y * SIDE..(y + 1) * SIDE];
            if y == self.y || y == bottom {
                row[self.x..=right].fill(255);
            } else {
                row[self.x] = 255;
                row[right] = 255;
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct TrackedFace {
    bounds: FaceBox,
    signature: [u8; FACE_SAMPLES],
}

impl TrackedFace {
    fn is_still_in(&self, pixels: &[u8; IMAGE_BYTES]) -> bool {
        let signature = self.bounds.signature(pixels);
        let deltas = signature
            .iter()
            .zip(&self.signature)
            .map(|(&current, &reference)| i32::from(current) - i32::from(reference));
        // Auto-exposure can move most luma samples together. Anchor the
        // signature to the last detector hit so gradual motion cannot drift.
        let exposure = deltas.clone().sum::<i32>() / FACE_SAMPLES as i32;
        if exposure.abs() > 24 {
            return false;
        }
        let mut difference = 0;
        let mut changed_samples = 0;
        for delta in deltas {
            let residual = (delta - exposure).abs();
            difference += residual;
            changed_samples += usize::from(residual > 20);
        }
        difference <= 7 * FACE_SAMPLES as i32 && changed_samples <= FACE_GRID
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

    pub async fn track(&mut self, pixels: &[u8; IMAGE_BYTES]) -> Result<Option<FaceBox>, G2gError> {
        if let Some(previous) = self.tracked {
            if self.frames_since_inference < REFRESH_AFTER && previous.is_still_in(pixels) {
                self.frames_since_inference += 1;
                return Ok(Some(previous.bounds));
            }
        }

        // Input scale 1 and zero point -128. Convert from luma to the int8 bit pattern.
        for (quantized, &luma) in self.input.iter_mut().zip(pixels) {
            *quantized = luma ^ 0x80;
        }
        self.model.run(&self.input, &mut self.output).await?;
        self.frames_since_inference = 0;
        let detected = strongest_face(&self.output);
        self.tracked = detected.map(|bounds| TrackedFace {
            bounds,
            signature: bounds.signature(pixels),
        });
        Ok(detected)
    }

    pub async fn check(
        &mut self,
        foreground: &[u8; IMAGE_BYTES],
        background: &[u8; IMAGE_BYTES],
    ) -> Result<(), G2gError> {
        let start = esp_hal::time::Instant::now();
        let initial = self.track(foreground).await?;
        let elapsed = start.elapsed().as_millis();
        let stationary = initial.is_some() && self.track(foreground).await? == initial;
        let cleared = self.track(background).await?.is_none();
        let verdict = if stationary && cleared {
            "OK"
        } else {
            "MISMATCH"
        };
        println!("{verdict} YuNet face tracking on reference images, inference {elapsed} ms");
        self.tracked = None;
        Ok(())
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

fn strongest_face(output: &[u8; OUTPUT_BYTES]) -> Option<FaceBox> {
    // The conversion packs two probabilities scaled by four, then the four box coordinates.
    let decode = |byte: u8| (f32::from(byte as i8) + 67.0) * 0.020_428_138;
    let probability = |byte| (decode(byte) * 0.25).clamp(0.0, 1.0);
    let mut best_score = 0.65 * 0.65;
    let mut best = None;
    let mut cells = output.chunks_exact(VALUES);

    for stride in STRIDES {
        let grid = SIDE / stride;
        for (index, cell) in cells.by_ref().take(grid * grid).enumerate() {
            let score = probability(cell[0]) * probability(cell[1]);
            if score <= best_score {
                continue;
            }

            let stride = stride as f32;
            let cx = (index.rem_euclid(grid) as f32 + decode(cell[2])) * stride;
            let cy = ((index / grid) as f32 + decode(cell[3])) * stride;
            let half_width = 0.5 * libm::expf(decode(cell[4])) * stride;
            let half_height = 0.5 * libm::expf(decode(cell[5])) * stride;
            let x = (cx - half_width).clamp(0.0, SIDE as f32) as usize;
            let y = (cy - half_height).clamp(0.0, SIDE as f32) as usize;
            let right = libm::ceilf((cx + half_width).clamp(0.0, SIDE as f32)) as usize;
            let bottom = libm::ceilf((cy + half_height).clamp(0.0, SIDE as f32)) as usize;
            if right > x && bottom > y {
                best = Some(FaceBox {
                    x,
                    y,
                    width: right - x,
                    height: bottom - y,
                });
                best_score = score;
            }
        }
    }
    best
}
