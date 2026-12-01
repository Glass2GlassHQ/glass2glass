// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::mem::MaybeUninit;
use core::ptr::addr_of;

use embassy_sync::blocking_mutex::raw::CriticalSectionRawMutex;
use embassy_sync::mutex::Mutex;
use embassy_sync::signal::Signal;
use esp_hal::time::Instant;
use esp_println::println;
use g2g_core::error::G2gError;
use g2g_core::frame::Frame;
use g2g_core::rtp::{ClassificationExtension, DetectionBox, DetectionExtension};
use g2g_core::st2110video::Sampling;
use g2g_core::staticpool::StaticLendRing;
use g2g_core::{
    run_source_transform_sink, Chain, StaticSink, StaticTransform, TensorDType, TensorLayout,
    TensorShape,
};
use g2g_mcu::{
    FrameGrabber, GrabberSrc, Int8Quantize, PacketSender, PixelMapping, RawVideoRtpSend,
    TensorFormat, TensorInference, TimedCapture,
};

use crate::tflm::{self, TflmModel};

pub const SIDE: usize = 96;
pub const IMAGE_BYTES: usize = SIDE * SIDE;
const CLASSES: usize = 2;
const PERSON: usize = 1;
pub const ARENA_BYTES: usize = 128 * 1024;

const IMAGE_FORMAT: TensorFormat = TensorFormat {
    dtype: TensorDType::U8,
    shape: TensorShape::new([1, SIDE as u32, SIDE as u32, 1]),
    layout: TensorLayout::Nhwc,
};
const INPUT_FORMAT: TensorFormat = TensorFormat {
    dtype: TensorDType::I8,
    ..IMAGE_FORMAT
};
const OUTPUT_FORMAT: TensorFormat = TensorFormat {
    dtype: TensorDType::I8,
    shape: TensorShape::new([1, CLASSES as u32]),
    layout: TensorLayout::Nhwc,
};
// person_detect.tflite's input quantization.
const INPUT_SCALE: f32 = 1.0 / 127.5;
const INPUT_ZERO_POINT: i32 = -1;
// person_detect.tflite's output quantization: probability = (q + 128) / 256.
const OUTPUT_ZERO_POINT: i32 = -128;
const OUTPUT_STEPS: f32 = 256.0;

const SAMPLE_COUNT: usize = 10;
macro_rules! sample {
    ($index:literal) => {
        include_bytes!(concat!(
            env!("ESP_TFLM_DIR"),
            "/examples/person_detection/static_images/sample_images/image",
            $index
        ))
    };
}
pub static SAMPLES: [&[u8; IMAGE_BYTES]; SAMPLE_COUNT] = [
    sample!("0"),
    sample!("1"),
    sample!("2"),
    sample!("3"),
    sample!("4"),
    sample!("5"),
    sample!("6"),
    sample!("7"),
    sample!("8"),
    sample!("9"),
];
// tools/esp-tflm-reference.sh, TFLite Micro's reference kernels on the host.
const SAMPLE_SCORES: [[i8; CLASSES]; SAMPLE_COUNT] = [
    [-115, 115],
    [39, -39],
    [-115, 115],
    [-67, 67],
    [-111, 111],
    [100, -100],
    [-97, 97],
    [98, -98],
    [-114, 114],
    [-83, 83],
];

extern "C" {
    static g_person_detect_model_data: u8;
    static g_person_detect_model_data_len: i32;
}

pub fn load_model(arena: &'static mut [MaybeUninit<u8>]) -> Result<TflmModel, G2gError> {
    // SAFETY: person_detect_model_data.cc defines both symbols, an 8-byte aligned array and its length.
    let model = unsafe {
        core::slice::from_raw_parts(
            addr_of!(g_person_detect_model_data),
            g_person_detect_model_data_len as usize,
        )
    };
    tflm::load("person_detect", model, arena, INPUT_FORMAT, OUTPUT_FORMAT)
}

pub fn person_probability(scores: [i8; CLASSES]) -> f32 {
    (scores[PERSON] as i32 - OUTPUT_ZERO_POINT) as f32 / OUTPUT_STEPS
}

pub struct ScoreSink<F: FnMut([i8; CLASSES])> {
    pub on_scores: F,
}

impl<F: FnMut([i8; CLASSES])> StaticSink for ScoreSink<F> {
    async fn consume(&mut self, frame: Frame) -> Result<(), G2gError> {
        let Some(&[no_person, person]) = frame.domain.as_system_slice() else {
            return Err(G2gError::CapsMismatch);
        };
        (self.on_scores)([no_person as i8, person as i8]);
        Ok(())
    }
}

pub async fn run_person_graph(
    grabber: impl FrameGrabber,
    image_limit: Option<u32>,
    image_interval_ns: u64,
    model: &mut TflmModel,
    front: impl StaticTransform,
    sink: impl StaticSink,
) -> Result<(), G2gError> {
    let image_ring: StaticLendRing<1, IMAGE_BYTES> = StaticLendRing::new();
    let input_ring: StaticLendRing<1, IMAGE_BYTES> = StaticLendRing::new();
    let score_ring: StaticLendRing<1, CLASSES> = StaticLendRing::new();
    // SAFETY (every `with_ring` below): the rings are locals of this function
    // and outlive the pipeline run, which drains before returning.
    let quantize = unsafe {
        Int8Quantize::with_ring(IMAGE_FORMAT, INPUT_SCALE, INPUT_ZERO_POINT, &input_ring)
    }?
    .with_pixel_mapping(PixelMapping::Int8Range)?;
    // SAFETY: as above.
    let inference = unsafe { TensorInference::with_ring(model, &score_ring) };
    if quantize.output_format() != inference.input_format() {
        return Err(G2gError::CapsMismatch);
    }
    // SAFETY: as above.
    let source = unsafe { GrabberSrc::with_ring(grabber, &image_ring, image_interval_ns) };
    let source = match image_limit {
        Some(images) => source.with_frame_limit(images),
        None => source,
    };
    run_source_transform_sink(source, Chain(front, Chain(quantize, inference)), sink).await
}

struct Unchanged;

impl StaticTransform for Unchanged {
    async fn process(&mut self, input: Frame) -> Result<Option<Frame>, G2gError> {
        Ok(Some(input))
    }
}

struct SampleImages {
    next: usize,
}

impl FrameGrabber for SampleImages {
    async fn capture(&mut self, buf: &mut [u8]) -> Result<usize, G2gError> {
        let (Some(image), Some(slot)) = (SAMPLES.get(self.next), buf.get_mut(..IMAGE_BYTES)) else {
            return Err(G2gError::CapsMismatch);
        };
        slot.copy_from_slice(image.as_slice());
        self.next += 1;
        Ok(IMAGE_BYTES)
    }
}

pub fn check_samples(model: &mut TflmModel) -> bool {
    let mut matches = 0;
    let mut index = 0;
    let start = Instant::now();
    let sink = ScoreSink {
        on_scores: |scores: [i8; CLASSES]| {
            if Some(&scores) == SAMPLE_SCORES.get(index) {
                matches += 1;
            } else {
                println!("MISMATCH person image{index}: {scores:?}");
            }
            index += 1;
        },
    };
    let result = g2g_core::drive_ready(run_person_graph(
        SampleImages { next: 0 },
        Some(SAMPLE_COUNT as u32),
        1,
        model,
        Unchanged,
        sink,
    ));
    let micros_per_image = start.elapsed().as_micros() / SAMPLE_COUNT as u64;
    let passed = matches!(result, Some(Ok(()))) && matches == SAMPLE_COUNT;
    let verdict = if passed { "OK" } else { "MISMATCH" };
    println!("{verdict} person: {matches} of {SAMPLE_COUNT} sample images equal the reference kernels, {micros_per_image} us per image");
    passed
}

// the frame period measured through person_detect on this board
const CAMERA_FRAME_INTERVAL_NS: u64 = 64_000_000;

const RTP_PAYLOAD_TYPE: u8 = 96;
const RTP_SSRC: u32 = 0x6732_6732;
// fits a 1500-byte MTU after the IP and UDP headers
pub const RTP_PACKET_BYTES: usize = 1400;
const CLASSIFICATION_EXTENSION_ID: u8 = 1;
const DETECTION_EXTENSION_ID: u8 = 2;
const FACE_CLASS: &str = "face";
const DETECTION_BYTES: usize = 1 + FACE_CLASS.len() + DetectionBox::WIRE_LEN;
// RFC 8285 one-byte header elements carry at most 16 bytes
const LABEL_BYTES: usize = 16;
pub const LABELLED_FRAME_BYTES: usize = IMAGE_BYTES + 1 + DETECTION_BYTES + LABEL_BYTES;

// a pictured frame waits for its label in one slot while the newest labelled frame waits for the sender in the other
struct HandoffSlots {
    frames: [&'static mut [u8; LABELLED_FRAME_BYTES]; 2],
    pictured: Option<PreviewFrame>,
    labelled: Option<PreviewFrame>,
}

#[derive(Clone, Copy)]
struct PreviewFrame {
    slot: usize,
    frame_bytes: usize,
    capture_ns: u64,
}

pub struct FrameHandoff {
    slots: Mutex<CriticalSectionRawMutex, HandoffSlots>,
    ready: Signal<CriticalSectionRawMutex, ()>,
}

impl FrameHandoff {
    pub fn new(frames: [&'static mut [u8; LABELLED_FRAME_BYTES]; 2]) -> Self {
        Self {
            slots: Mutex::new(HandoffSlots {
                frames,
                pictured: None,
                labelled: None,
            }),
            ready: Signal::new(),
        }
    }

    async fn picture(
        &self,
        pixels: &[u8; IMAGE_BYTES],
        detection: Option<DetectionBox>,
        #[cfg(feature = "detection-boxes")] pixelated: &crate::face::PixelatedBlocks,
        capture_ns: u64,
    ) {
        let mut slots = self.slots.lock().await;
        let slot = slots.labelled.map_or(0, |labelled| 1 - labelled.slot);
        let (preview, trailer) = slots.frames[slot].split_at_mut(IMAGE_BYTES);
        let preview: &mut [u8; IMAGE_BYTES] = preview
            .try_into()
            .expect("the preview is the first IMAGE_BYTES of the slot");
        preview.copy_from_slice(pixels);
        #[cfg(feature = "detection-boxes")]
        pixelated.pixelate(preview);
        let len = detection.map_or(0, |bbox| {
            DetectionExtension::write(&[(FACE_CLASS, bbox)], &mut trailer[1..])
                .expect("face detection fits the trailer")
        });
        trailer[0] = len as u8;
        slots.pictured = Some(PreviewFrame {
            slot,
            frame_bytes: IMAGE_BYTES + 1 + len,
            capture_ns,
        });
    }

    fn label(&self, classification: ClassificationExtension<'_>) {
        let Ok(mut slots) = self.slots.try_lock() else {
            return;
        };
        let Some(mut picture) = slots.pictured.take() else {
            return;
        };
        let label_bytes = classification
            .write(&mut slots.frames[picture.slot][picture.frame_bytes..])
            .expect("class names fit a one-byte header element");
        picture.frame_bytes += label_bytes;
        slots.labelled = Some(picture);
        self.ready.signal(());
    }

    async fn take(&self, buf: &mut [u8]) -> Result<TimedCapture, G2gError> {
        loop {
            self.ready.wait().await;
            let mut slots = self.slots.lock().await;
            // a label that lands while the sender waits for the lock leaves the signal set with no frame behind it
            let Some(labelled) = slots.labelled.take() else {
                continue;
            };
            let frame = &slots.frames[labelled.slot][..labelled.frame_bytes];
            buf.get_mut(..labelled.frame_bytes)
                .ok_or(G2gError::CapsMismatch)?
                .copy_from_slice(frame);
            return Ok(TimedCapture {
                bytes: labelled.frame_bytes,
                capture_ns: Some(labelled.capture_ns),
            });
        }
    }
}

struct HandOff<'h> {
    handoff: &'h FrameHandoff,
    #[cfg(feature = "detection-boxes")]
    face: &'h mut crate::face::FaceDetector,
}

impl StaticTransform for HandOff<'_> {
    async fn process(&mut self, input: Frame) -> Result<Option<Frame>, G2gError> {
        let pixels: &[u8; IMAGE_BYTES] = input
            .domain
            .as_system_slice()
            .and_then(|pixels| pixels.try_into().ok())
            .ok_or(G2gError::CapsMismatch)?;
        #[cfg(feature = "detection-boxes")]
        let faces = self.face.track(pixels).await?;
        #[cfg(feature = "detection-boxes")]
        let detection = faces.strongest.and_then(|face| face.detection());
        #[cfg(not(feature = "detection-boxes"))]
        let detection = None;
        self.handoff
            .picture(
                pixels,
                detection,
                #[cfg(feature = "detection-boxes")]
                &faces.pixelated,
                input.timing.pts_ns,
            )
            .await;
        Ok(Some(input))
    }
}

pub async fn watch(
    model: &mut TflmModel,
    #[cfg(feature = "detection-boxes")] face: &mut crate::face::FaceDetector,
    camera: impl FrameGrabber,
    handoff: &FrameHandoff,
) -> Result<(), G2gError> {
    #[cfg(not(feature = "camera-preview"))]
    let mut last = Instant::now();
    let sink = ScoreSink {
        on_scores: |scores: [i8; CLASSES]| {
            let probability = person_probability(scores);
            let classification = if probability > 0.5 {
                ClassificationExtension {
                    confidence: probability,
                    name: "person",
                }
            } else {
                ClassificationExtension {
                    confidence: 1.0 - probability,
                    name: "nobody",
                }
            };
            handoff.label(classification);
            #[cfg(not(feature = "camera-preview"))]
            {
                let now = Instant::now();
                println!(
                    "{:<7} {probability:.2} {} ms",
                    classification.name,
                    (now - last).as_millis()
                );
                last = now;
            }
        },
    };
    let front = HandOff {
        handoff,
        #[cfg(feature = "detection-boxes")]
        face,
    };
    run_person_graph(camera, None, CAMERA_FRAME_INTERVAL_NS, model, front, sink).await
}

struct HandedFrames<'h> {
    handoff: &'h FrameHandoff,
}

impl FrameGrabber for HandedFrames<'_> {
    async fn capture(&mut self, buf: &mut [u8]) -> Result<usize, G2gError> {
        Ok(self.handoff.take(buf).await?.bytes)
    }

    async fn capture_timed(&mut self, buf: &mut [u8]) -> Result<TimedCapture, G2gError> {
        self.handoff.take(buf).await
    }
}

struct DiscardFrames;

impl StaticSink for DiscardFrames {
    async fn consume(&mut self, _frame: Frame) -> Result<(), G2gError> {
        Ok(())
    }
}

pub async fn stream(handoff: &FrameHandoff, sender: impl PacketSender) -> Result<(), G2gError> {
    let rtp = RawVideoRtpSend::<_, RTP_PACKET_BYTES>::new(
        sender,
        Sampling::Gray8,
        SIDE,
        SIDE,
        RTP_PAYLOAD_TYPE,
        RTP_SSRC,
    )
    .ok_or(G2gError::CapsMismatch)?
    .with_trailer_extension(CLASSIFICATION_EXTENSION_ID)
    .with_prefixed_trailer_extension(DETECTION_EXTENSION_ID);
    let ring: StaticLendRing<1, LABELLED_FRAME_BYTES> = StaticLendRing::new();
    // SAFETY: the ring is a local of this function and outlives the graph run.
    let source =
        unsafe { GrabberSrc::with_ring(HandedFrames { handoff }, &ring, CAMERA_FRAME_INTERVAL_NS) };
    run_source_transform_sink(source, rtp, DiscardFrames).await
}
