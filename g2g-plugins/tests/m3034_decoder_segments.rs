// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(any(
    feature = "ffmpeg",
    feature = "dav1d",
    feature = "rav1d",
    all(target_os = "linux", feature = "openh264"),
    all(target_os = "linux", feature = "nvdec"),
    all(target_os = "windows", feature = "mf-decode"),
    all(target_os = "windows", feature = "d3d12-decode"),
    all(target_os = "macos", feature = "vtdecode"),
    all(
        any(target_os = "linux", target_os = "windows"),
        feature = "vulkan-video"
    ),
))]

#[path = "common/collect_sink.rs"]
mod collect_sink;

use collect_sink::{feed_in_chunks, CollectSink};
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{AsyncElement, Caps, Segment};

struct Stream {
    caps: Caps,
    units: Vec<(Vec<u8>, FrameTiming)>,
}

impl Stream {
    async fn demuxed(mut demuxer: impl AsyncElement, container: Caps, file: &[u8]) -> Self {
        demuxer.configure_pipeline(&container).expect("configure");
        let mut sink = CollectSink::default();
        feed_in_chunks(&mut demuxer, file, &mut sink).await;
        let mut caps = None;
        let mut units = Vec::new();
        for packet in sink.packets {
            match packet {
                PipelinePacket::CapsChanged(changed) => caps = Some(changed),
                PipelinePacket::DataFrame(frame) => {
                    units.push((system_bytes(&frame), frame.timing));
                }
                _ => {}
            }
        }
        Self {
            caps: caps.expect("the demuxer reports the stream"),
            units,
        }
    }

    // 30 pictures with B-frames, the first presented two frames late
    #[cfg(any(
        feature = "ffmpeg",
        all(target_os = "linux", feature = "openh264"),
        all(target_os = "linux", feature = "nvdec"),
        all(target_os = "windows", feature = "mf-decode"),
        all(target_os = "windows", feature = "d3d12-decode"),
        all(target_os = "macos", feature = "vtdecode"),
        all(
            any(target_os = "linux", target_os = "windows"),
            feature = "vulkan-video"
        ),
    ))]
    async fn h264() -> Self {
        let container = Caps::ByteStream {
            encoding: g2g_core::ByteStreamEncoding::Mp4,
        };
        let demuxer = g2g_plugins::mp4demux::Mp4Demux::new();
        let file = include_bytes!("fixtures/h264_64x48_bframes_elst.mp4");
        Self::demuxed(demuxer, container, file).await
    }

    #[cfg(any(feature = "dav1d", feature = "rav1d"))]
    async fn av1() -> Self {
        let container = Caps::ByteStream {
            encoding: g2g_core::ByteStreamEncoding::Ivf,
        };
        let demuxer = g2g_plugins::ivfdemux::IvfDemux::new();
        let file = include_bytes!("fixtures/av1_321x181_10bit.ivf");
        Self::demuxed(demuxer, container, file).await
    }

    fn presentation_times(&self) -> Vec<u64> {
        let mut times: Vec<u64> = self.units.iter().map(|(_, timing)| timing.pts_ns).collect();
        times.sort_unstable();
        times
    }
}

fn system_bytes(frame: &Frame) -> Vec<u8> {
    frame
        .domain
        .require_system_slice("test")
        .expect("system memory")
        .to_vec()
}

// one pass over the stream: its segment, and how far its timestamps move
struct Pass {
    segment: Segment,
    shift_ns: u64,
}

struct Picture {
    segment: Segment,
    pts_ns: u64,
}

async fn decode(decoder: &mut impl AsyncElement, stream: &Stream, passes: &[Pass]) -> Vec<Picture> {
    decoder.configure_pipeline(&stream.caps).expect("configure");
    let mut sink = CollectSink::default();
    for pass in passes {
        let segment = PipelinePacket::Segment(pass.segment);
        decoder.process(segment, &mut sink).await.expect("segment");
        for (bytes, timing) in &stream.units {
            let timing = FrameTiming {
                pts_ns: timing.pts_ns + pass.shift_ns,
                dts_ns: timing.dts_ns + pass.shift_ns,
                ..*timing
            };
            let frame = Frame::from_system_bytes(bytes.clone(), timing, 0);
            decoder
                .process(PipelinePacket::DataFrame(frame), &mut sink)
                .await
                .expect("access unit");
        }
    }
    decoder
        .process(PipelinePacket::Eos, &mut sink)
        .await
        .expect("end of stream");

    let mut segment = None;
    let mut pictures = Vec::new();
    for packet in sink.packets {
        match packet {
            PipelinePacket::Segment(sent) => segment = Some(sent),
            PipelinePacket::DataFrame(frame) => pictures.push(Picture {
                segment: segment.expect("a segment ahead of the first picture"),
                pts_ns: frame.timing.pts_ns,
            }),
            _ => {}
        }
    }
    assert_eq!(
        segment,
        passes.last().map(|pass| pass.segment),
        "the last segment goes out"
    );
    pictures
}

// Media Foundation counts in 100 ns ticks
const TIMESTAMP_PRECISION_NS: u64 = 100;

// two passes over the stream, and every picture leaves under the segment its access unit arrived under
async fn assert_pictures_keep_their_segment<D: AsyncElement>(decoder: fn() -> D, stream: Stream) {
    let times = stream.presentation_times();
    let (first, last) = (times[0], times[times.len() - 1]);
    let frame_ns = times[1] - times[0];
    let duration_ns = last + frame_ns - first;
    let whole = Segment {
        start: first,
        ..Segment::new()
    };
    let without_last = Segment {
        stop: Some(last),
        ..whole
    };
    let later = Segment {
        start: first + duration_ns,
        base: duration_ns,
        ..Segment::new()
    };
    let replay = Segment {
        base: duration_ns,
        ..whole
    };
    for (first_segment, second_segment, shift_ns) in [
        (whole, later, duration_ns),
        (without_last, later, duration_ns),
        (whole, replay, 0),
        (without_last, replay, 0),
    ] {
        let passes = [
            Pass {
                segment: first_segment,
                shift_ns: 0,
            },
            Pass {
                segment: second_segment,
                shift_ns,
            },
        ];
        let expected: Vec<(Segment, u64)> = passes
            .iter()
            .flat_map(|pass| {
                times
                    .iter()
                    .map(move |time| (pass.segment, time + pass.shift_ns))
            })
            .filter(|(segment, pts_ns)| segment.presents(*pts_ns))
            .collect();
        let pictures = decode(&mut decoder(), &stream, &passes).await;
        let segments_match = pictures
            .iter()
            .zip(&expected)
            .all(|(picture, (segment, _))| picture.segment == *segment);
        let times_match = pictures
            .iter()
            .zip(&expected)
            .all(|(picture, (_, pts_ns))| {
                picture.pts_ns.abs_diff(*pts_ns) < TIMESTAMP_PRECISION_NS
            });
        assert!(
            pictures.len() == expected.len() && segments_match && times_match,
            "{first_segment:?} then {second_segment:?}: {} pictures of {}, segments match: {segments_match}, times match: {times_match}",
            pictures.len(),
            expected.len(),
        );
    }
}

#[cfg(feature = "ffmpeg")]
#[tokio::test]
async fn ffmpegdec_pictures_keep_their_segment() {
    let stream = Stream::h264().await;
    assert_pictures_keep_their_segment(g2g_plugins::ffmpegdec::FfmpegVideoDec::new, stream).await;
}

#[cfg(all(target_os = "linux", feature = "openh264"))]
#[tokio::test]
async fn openh264dec_pictures_keep_their_segment() {
    let stream = Stream::h264().await;
    assert_pictures_keep_their_segment(g2g_plugins::openh264dec::OpenH264Dec::new, stream).await;
}

#[cfg(feature = "dav1d")]
#[tokio::test]
async fn dav1ddec_pictures_keep_their_segment() {
    let stream = Stream::av1().await;
    assert_pictures_keep_their_segment(g2g_plugins::dav1ddec::Dav1dDec::new, stream).await;
}

#[cfg(feature = "rav1d")]
#[tokio::test]
async fn rav1ddec_pictures_keep_their_segment() {
    let stream = Stream::av1().await;
    assert_pictures_keep_their_segment(g2g_plugins::rav1ddec::Rav1dDec::new, stream).await;
}

// concurrent device creation crashes some drivers
#[cfg(any(
    all(target_os = "linux", feature = "nvdec"),
    all(target_os = "windows", feature = "d3d12-decode"),
    all(
        any(target_os = "linux", target_os = "windows"),
        feature = "vulkan-video"
    ),
))]
static GPU_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[cfg(all(target_os = "linux", feature = "nvdec"))]
#[tokio::test]
async fn nvdec_pictures_keep_their_segment() {
    use g2g_core::memory::{DomainSet, MemoryDomainKind};
    use g2g_core::AllocationParams;
    let _gpu = GPU_LOCK.lock().await;
    let stream = Stream::h264().await;
    if let Err(error) = g2g_plugins::nvdec::NvDec::new().configure_pipeline(&stream.caps) {
        eprintln!("skipping: no NVDEC device ({error:?})");
        return;
    }
    // NVDEC runs out of output surfaces while the test has every picture
    let copying_decoder = || {
        let mut decoder = g2g_plugins::nvdec::NvDec::new();
        decoder.configure_allocation(&AllocationParams {
            accepts: DomainSet::only(MemoryDomainKind::System),
            ..Default::default()
        });
        decoder
    };
    assert_pictures_keep_their_segment(copying_decoder, stream).await;
}

#[cfg(all(
    any(target_os = "linux", target_os = "windows"),
    feature = "vulkan-video"
))]
#[tokio::test]
async fn vulkanvideodec_pictures_keep_their_segment() {
    use g2g_plugins::vulkanvideo::{open_h264_decode_device, VulkanVideoDec};
    let _gpu = GPU_LOCK.lock().await;
    if let Err(error) = open_h264_decode_device().await {
        eprintln!("skipping: no Vulkan H.264 decode device ({error:?})");
        return;
    }
    let stream = Stream::h264().await;
    assert_pictures_keep_their_segment(VulkanVideoDec::new, stream).await;
}

#[cfg(all(target_os = "windows", feature = "d3d12-decode"))]
#[tokio::test]
async fn d3d12h264dec_pictures_keep_their_segment() {
    use g2g_plugins::d3d12videodec::{D3D12DecodeSupport, D3D12H264Dec};
    let _gpu = GPU_LOCK.lock().await;
    if let Err(error) = &D3D12DecodeSupport::get().h264 {
        eprintln!("skipping: no D3D12 H.264 decode device ({error:?})");
        return;
    }
    let stream = Stream::h264().await;
    assert_pictures_keep_their_segment(D3D12H264Dec::new, stream).await;
}

#[cfg(all(target_os = "windows", feature = "mf-decode"))]
#[tokio::test]
async fn mfdecode_pictures_keep_their_segment() {
    let stream = Stream::h264().await;
    assert_pictures_keep_their_segment(g2g_plugins::mfdecode::MfDecode::new, stream).await;
}

#[cfg(all(target_os = "macos", feature = "vtdecode"))]
#[tokio::test]
async fn vtdecode_pictures_keep_their_segment() {
    let stream = Stream::h264().await;
    assert_pictures_keep_their_segment(g2g_plugins::vtdecode::VtDecode::h264, stream).await;
}

#[cfg(any(
    feature = "ffmpeg",
    feature = "dav1d",
    feature = "rav1d",
    all(target_os = "linux", feature = "openh264"),
))]
async fn assert_a_repeated_item_shows_its_pictures_twice(fixture: &str) {
    let uri = format!(
        "file:///{}/tests/fixtures/{fixture}",
        env!("CARGO_MANIFEST_DIR")
            .replace('\\', "/")
            .trim_start_matches('/')
    );
    let mut played = Vec::new();
    for iterations in [1, 2] {
        let output = std::env::temp_dir().join(format!(
            "g2g-m3034-{}-{fixture}-{iterations}.yuv",
            std::process::id()
        ));
        let line = format!(
            "uriplaylistbin uris={uri} iterations={iterations} ! filesink location={}",
            output.to_str().expect("a UTF-8 path").replace('\\', "/")
        );
        let registry = g2g_plugins::registry::default_registry();
        let graph = g2g_core::runtime::parse_launch(&registry, &line).expect("the line parses");
        g2g_core::runtime::run_graph(graph, &ZeroClock, 2)
            .await
            .expect("it plays");
        played.push(std::fs::read(&output).expect("the pictures"));
        std::fs::remove_file(&output).expect("the output is removed");
    }
    assert!(!played[0].is_empty());
    let sizes = (played[0].len(), played[1].len());
    assert!(
        played[1] == played[0].repeat(2),
        "{fixture}: once and twice wrote {sizes:?} bytes"
    );
}

#[cfg(any(
    feature = "ffmpeg",
    feature = "dav1d",
    feature = "rav1d",
    all(target_os = "linux", feature = "openh264"),
))]
struct ZeroClock;
#[cfg(any(
    feature = "ffmpeg",
    feature = "dav1d",
    feature = "rav1d",
    all(target_os = "linux", feature = "openh264"),
))]
impl g2g_core::PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

// its edit list starts past the keyframe
#[cfg(any(feature = "dav1d", feature = "rav1d"))]
#[tokio::test]
async fn a_repeated_item_shows_the_pictures_its_edit_list_presents() {
    assert_a_repeated_item_shows_its_pictures_twice("av1_321x181_24fps_elst.mp4").await;
}

// the parser learns where the last picture ends from the first bytes of the next item
#[cfg(any(feature = "ffmpeg", all(target_os = "linux", feature = "openh264")))]
#[tokio::test]
async fn a_repeated_transport_stream_shows_its_last_picture() {
    assert_a_repeated_item_shows_its_pictures_twice("h264_64x48_25fps_gop10.ts").await;
}
