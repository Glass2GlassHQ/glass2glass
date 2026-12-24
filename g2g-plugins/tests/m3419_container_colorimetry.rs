// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(
    target_os = "linux",
    feature = "ffmpeg",
    feature = "mjpeg-encode",
    feature = "openh264",
    feature = "vpx"
))]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/launch.rs"]
mod launch;

use std::path::{Path, PathBuf};

use collect_sink::{feed_in_chunks, CollectSink};
use g2g_core::{AsyncElement, ByteStreamEncoding, Caps, Colorimetry, PipelinePacket, PropValue};
use g2g_plugins::flvdemux::FlvDemux;
use g2g_plugins::mkvdemux::MkvDemux;
use g2g_plugins::mp4demux::Mp4Demux;
use launch::{launch, launch_path, registry, try_run};

const SIDE: usize = 64;
const FRAMES: usize = 5;
const BT709_RED: [u8; 3] = [63, 102, 240];

struct TemporaryFile(PathBuf);

impl TemporaryFile {
    fn new(name: &str) -> Self {
        Self(std::env::temp_dir().join(format!("g2g-m3419-{}-{name}", std::process::id())))
    }
}

impl Drop for TemporaryFile {
    fn drop(&mut self) {
        std::fs::remove_file(&self.0).ok();
    }
}

fn red_clip(name: &str) -> TemporaryFile {
    let [luma, u, v] = BT709_RED;
    let picture = [
        vec![luma; SIDE * SIDE],
        vec![u; SIDE * SIDE / 4],
        vec![v; SIDE * SIDE / 4],
    ]
    .concat();
    let clip = TemporaryFile::new(name);
    std::fs::write(&clip.0, picture.repeat(FRAMES)).unwrap();
    clip
}

async fn mux(clip: &Path, colorimetry: &str, elements: &str, to: &Path) {
    let line = format!(
        "filesrc location={} bytestream-format=raw ! rawvideoparse format=I420 width={SIDE} \
         height={SIDE} framerate=25/1 ! video/x-raw,colorimetry={colorimetry} ! {elements} \
         ! filesink location={}",
        launch_path(clip),
        launch_path(to)
    );
    try_run(&registry(), &line).await.unwrap();
}

async fn demuxed_colorimetry(
    mut demuxer: impl AsyncElement,
    encoding: ByteStreamEncoding,
    stream: &str,
    file: &Path,
) -> Colorimetry {
    demuxer
        .set_property("stream", PropValue::Str(stream.into()))
        .unwrap();
    demuxer
        .configure_pipeline(&Caps::ByteStream { encoding })
        .unwrap();
    let mut sink = CollectSink::default();
    feed_in_chunks(&mut demuxer, &std::fs::read(file).unwrap(), &mut sink).await;
    demuxer
        .process(PipelinePacket::Eos, &mut sink)
        .await
        .unwrap();
    let is_frame = |packet: &PipelinePacket| matches!(packet, PipelinePacket::DataFrame(_));
    let first_frame = sink.packets.iter().position(is_frame).expect("a frame");
    let announced = sink.packets[..first_frame]
        .iter()
        .rev()
        .find_map(|packet| match packet {
            PipelinePacket::CapsChanged(caps) => Some(caps.colorimetry()),
            _ => None,
        });
    announced.expect("caps ahead of the first frame")
}

#[tokio::test]
async fn containers_keep_the_colorimetry_of_every_codec() {
    let clip = red_clip("codecs.yuv");
    let file = TemporaryFile::new("codecs.media");
    for (encoder, stream) in [
        ("vpxenc codec=vp8", "vp8"),
        ("vp9enc ! vp9parse", "vp9"),
        ("openh264enc ! h264parse", "h264"),
        ("identity", "raw-i420"),
    ] {
        for colorimetry in ["bt709", "1:6:14:7", "2:4:0:1"] {
            let expected = Colorimetry::from_gst_string(colorimetry).unwrap();
            for muxer in [
                "matroskamux",
                "matroskamux streamable=true",
                "mp4mux",
                "mp4mux fragmented=true",
            ] {
                let line = format!("{encoder} ! {muxer}");
                mux(&clip.0, colorimetry, &line, &file.0).await;
                let read = if muxer.starts_with("mp4mux") {
                    let container = ByteStreamEncoding::Mp4;
                    demuxed_colorimetry(Mp4Demux::new(), container, stream, &file.0).await
                } else {
                    let container = ByteStreamEncoding::Matroska;
                    demuxed_colorimetry(MkvDemux::new(), container, stream, &file.0).await
                };
                assert_eq!(read, expected, "{line}, {colorimetry}");
            }
        }
    }
}

#[tokio::test]
async fn flv_keeps_the_colorimetry_of_vp9() {
    let clip = red_clip("flv.yuv");
    let file = TemporaryFile::new("vp9.flv");
    for colorimetry in ["bt709", "1:6:14:7", "2:4:0:1"] {
        let expected = Colorimetry::from_gst_string(colorimetry).unwrap();
        let line = "vp9enc ! vp9parse ! eflvmux";
        mux(&clip.0, colorimetry, line, &file.0).await;
        let container = ByteStreamEncoding::Flv;
        let read = demuxed_colorimetry(FlvDemux::new(), container, "vp9", &file.0).await;
        assert_eq!(read, expected, "{colorimetry}");
    }
}

#[tokio::test]
async fn a_motion_jpeg_track_is_stated_as_jfif() {
    let clip = red_clip("jpeg.yuv");
    let file = TemporaryFile::new("jpeg.mkv");
    mux(&clip.0, "bt709", "mjpegenc ! matroskamux", &file.0).await;
    let container = ByteStreamEncoding::Matroska;
    let read = demuxed_colorimetry(MkvDemux::new(), container, "mjpeg", &file.0).await;
    assert_eq!(read, Colorimetry::JPEG);
}

#[tokio::test]
async fn bt709_red_stays_red_through_vp8_in_a_container() {
    let clip = red_clip("red.yuv");
    let file = TemporaryFile::new("red.media");
    for (muxer, demuxer) in [("matroskamux", "matroskademux"), ("mp4mux", "qtdemux")] {
        mux(
            &clip.0,
            "bt709",
            &format!("vpxenc codec=vp8 ! {muxer}"),
            &file.0,
        )
        .await;
        let pictures = launch(&format!(
            "filesrc location={} ! {demuxer} ! ffmpegdec ! videoconvert ! video/x-raw,format=RGBA",
            launch_path(&file.0)
        ))
        .await;
        assert_eq!(pictures.len(), FRAMES, "{muxer}");
        for rgba in pictures {
            let [red, green, blue, _] = rgba[..4] else {
                panic!("a picture holds pixels");
            };
            assert!(
                red >= 250 && green <= 5 && blue <= 5,
                "{muxer}: {red} {green} {blue}"
            );
        }
    }
}
