// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
mod fallback_fanout_common;
#[path = "common/restarted_container.rs"]
mod restarted_container;

use collect_sink::CollectSink;
use g2g_core::element::DynAsyncElement;
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{ByteStreamEncoding, Caps, G2gError, PropValue};
use g2g_plugins::registry::default_registry;
use g2g_plugins::typefind::sniff_caps;

use restarted_container::assert_plays_on;

const CHUNK_LEN: usize = 1000;

// the demuxers `decodebin` plugs behind a byte source, with the `stream` a fixture needs: `iv8demux` has no fixture, and `tsdemux` keeps its own timeline
const DEMUXERS: [(&str, Option<&str>, &str); 14] = [
    ("avidemux", None, "avi_h264_mp3.avi"),
    ("wavparse", None, "sine_8k_mono_s16le.wav"),
    ("aiffparse", None, "sine_8k_mono.aiff"),
    ("auparse", None, "sine_8k_mono.au"),
    ("y4mdec", None, "y4m_64x48_i420.y4m"),
    ("ivfdemux", None, "vp8_160x120.ivf"),
    ("multipartdemux", None, "testsrc2_32x32_closed.mpjpeg"),
    ("flvdemux", None, "av_seek_h264_aac.flv"),
    ("oggdemux", None, "vorbis_stereo_48k.ogg"),
    ("matroskademux", Some("h264"), "av_seek_h264_aac.mkv"),
    ("mpegpsdemux", None, "av_seek_mpeg2_mp2.mpg"),
    ("mxfdemux", Some("mpeg2"), "mxf_mpeg2_pcm.mxf"),
    ("qtdemux", None, "av_seek_h264_aac.mp4"),
    ("fmp4demux", None, "h264_64x48_bframes_frag.mp4"),
];

#[derive(Clone, Copy, PartialEq)]
enum Input {
    File,
    // what `RestartSrc` sends when a byte source ends, and ahead of the next one
    Gap,
    Flush,
    Eos,
}

fn chunk(bytes: &[u8]) -> PipelinePacket {
    PipelinePacket::DataFrame(Frame::from_system_bytes(
        bytes.to_vec(),
        FrameTiming::default(),
        0,
    ))
}

async fn demux(
    (name, stream, file): (&str, Option<&str>, &str),
    inputs: &[Input],
) -> Result<Vec<(u64, Vec<u8>)>, G2gError> {
    let path = format!("{}/tests/fixtures/{file}", env!("CARGO_MANIFEST_DIR"));
    let bytes = std::fs::read(path).unwrap();
    let mut element = default_registry().make_element(name).unwrap();
    if let Some(stream) = stream {
        let stream = PropValue::Str(stream.into());
        element.set_property("stream", stream).unwrap();
    }
    let caps = match name {
        // the file source declares a whole MP4 file, which sniffs as the streaming form
        "qtdemux" => Caps::ByteStream {
            encoding: ByteStreamEncoding::Mp4,
        },
        _ => sniff_caps(&bytes).unwrap(),
    };
    element.configure_pipeline(&caps)?;
    let element: &mut dyn DynAsyncElement = &mut *element;
    let mut sink = CollectSink::default();
    for input in inputs {
        match input {
            Input::File => {
                for bytes in bytes.chunks(CHUNK_LEN) {
                    element.process(chunk(bytes), &mut sink).await?;
                }
            }
            Input::Gap => {
                let gap = PipelinePacket::Gap {
                    pts_ns: 0,
                    duration_ns: 1,
                };
                element.process(gap, &mut sink).await?;
            }
            Input::Flush => element.process(PipelinePacket::Flush, &mut sink).await?,
            Input::Eos => element.process(PipelinePacket::Eos, &mut sink).await?,
        }
    }
    let frames = sink.packets.into_iter().filter_map(|packet| match packet {
        PipelinePacket::DataFrame(frame) => Some((
            frame.timing.pts_ns,
            frame.domain.as_system_slice().unwrap().to_vec(),
        )),
        _ => None,
    });
    Ok(frames.collect())
}

#[tokio::test]
async fn a_demuxer_puts_out_each_life_of_a_restarted_source_whole() {
    use Input::{Eos, File, Flush, Gap};
    let mut failed = Vec::new();
    for demuxer in DEMUXERS {
        let once = demux(demuxer, &[File, Eos]).await;
        let once = once.unwrap_or_else(|error| panic!("{demuxer:?}: {error:?}"));
        assert!(!once.is_empty(), "{demuxer:?}");
        let twice = [once.clone(), once.clone()].concat();
        for (inputs, expected) in [
            (&[File, Gap, Flush, File, Gap][..], &twice),
            // a source that dies halfway sends no gap
            (&[File, Flush, File, Gap], &twice),
            // the last source never delivered a byte
            (&[File, Gap, Flush, File, Gap, Flush, Eos], &twice),
            // the retry budget was spent
            (&[File, Gap, Eos], &once),
        ] {
            let played = demux(demuxer, inputs).await;
            // the frames held at a flush are dropped
            let whole = match (&played, inputs) {
                (Ok(played), [File, Flush, ..]) => played.ends_with(&once),
                (Ok(played), _) => played == expected,
                (Err(_), _) => false,
            };
            if !whole {
                let played = played.map(|played| played.len());
                failed.push(format!("{} {played:?} of {}", demuxer.0, expected.len()));
            }
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}

#[tokio::test]
async fn a_restarted_file_of_one_stream_plays_on_where_it_stopped() {
    for (file, kind, sink) in [
        ("av_seek_h264_mp3.avi", "video", "autovideosink"),
        ("y4m_64x48_i420.y4m", "video", "autovideosink"),
        ("sine_8k_mono_s16le.wav", "audio", "autoaudiosink"),
        ("sine_8k_mono.aiff", "audio", "autoaudiosink"),
        ("sine_8k_mono.au", "audio", "autoaudiosink"),
    ] {
        assert_plays_on(file, &[kind], &format!("! {sink}")).await;
    }
}
