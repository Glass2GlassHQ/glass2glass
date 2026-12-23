// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/tagged_av.rs"]
mod tagged_av;

use g2g_core::frame::PipelinePacket;
use g2g_core::{
    AsyncElement, AudioFormat, ByteStreamEncoding, Caps, MultiInputElement, Tag, TagScope,
};
use g2g_plugins::flvdemux::{forwardable_ports, FlvDemuxN};
use g2g_plugins::flvmuxn::FlvMuxN;
use g2g_plugins::id3demux::Id3Demux;
use g2g_plugins::id3v2mux::Id3V2Mux;
use g2g_plugins::mkvdemux::{MkvDemuxN, MkvStream};
use g2g_plugins::mkvmuxn::MkvMuxN;
use g2g_plugins::mp4muxn::Mp4MuxN;
use g2g_plugins::oggmuxn::OggMuxN;
use g2g_plugins::splitmuxsink::SplitMuxSink;
use g2g_plugins::tsdemux::{TsDemuxN, TsStream};
use g2g_plugins::tsmuxn::TsMux;
use tagged_av::{
    caps_of, demux, frame, mp4_demuxer, mux, opening_tags, stream_of, tags, Ports, WrittenFile,
    AUDIO, VIDEO,
};

fn title(text: &str) -> Tag {
    Tag::Title(text.into())
}

fn artist(text: &str) -> Tag {
    Tag::Artist(text.into())
}

fn french() -> Tag {
    Tag::Language("fra".into())
}

fn tagged(port: usize, lists: &[(&[Tag], TagScope)]) -> Vec<PipelinePacket> {
    lists
        .iter()
        .map(|(list, scope)| PipelinePacket::Tags {
            tags: tags(list),
            scope: *scope,
        })
        .chain(stream_of(port))
        .collect()
}

// a film with a commentary track, as a demuxer sends it
fn commented_film() -> Vec<Vec<PipelinePacket>> {
    let film: &[Tag] = &[title("Film"), artist("Someone")];
    vec![
        tagged(VIDEO, &[(film, TagScope::Global)]),
        tagged(
            AUDIO,
            &[
                (film, TagScope::Global),
                (&[title("Commentary"), french()], TagScope::Stream),
            ],
        ),
    ]
}

async fn demux_mkv(file: Vec<u8>) -> [Vec<PipelinePacket>; 2] {
    let mut demuxer = MkvDemuxN::new(vec![MkvStream::H264, MkvStream::Aac]);
    demux(&mut demuxer, ByteStreamEncoding::Matroska, file).await
}

async fn demux_mp4(file: Vec<u8>) -> [Vec<PipelinePacket>; 2] {
    let mut demuxer = mp4_demuxer(&file);
    demux(&mut demuxer, ByteStreamEncoding::Mp4, file).await
}

fn assert_commented_film(container: &str, ports: &[Vec<PipelinePacket>; 2]) {
    let scoped = |port: usize, wanted: TagScope| -> Vec<Tag> {
        opening_tags(&ports[port])
            .into_iter()
            .filter(|(_, scope)| *scope == wanted)
            .flat_map(|(list, _)| list.tags().to_vec())
            .collect()
    };
    for port in [VIDEO, AUDIO] {
        assert_eq!(
            scoped(port, TagScope::Global),
            [title("Film"), artist("Someone")],
            "{container} port {port}"
        );
    }
    let commentary = scoped(AUDIO, TagScope::Stream);
    assert_eq!(commentary.len(), 2, "{container}: {commentary:?}");
    assert!(
        commentary.contains(&title("Commentary")) && commentary.contains(&french()),
        "{container}: {commentary:?}"
    );
    assert!(scoped(VIDEO, TagScope::Stream).is_empty(), "{container}");
}

#[tokio::test]
async fn a_remux_keeps_the_tags_of_the_file_and_of_each_track() {
    let mkv = mux(MkvMuxN::new(2), commented_film()).await;
    let ports = demux_mkv(mkv).await;
    assert_commented_film("matroska", &ports);
    for fragmented in [false, true] {
        let muxer = Mp4MuxN::new(2).with_fragmented(fragmented);
        let mp4 = mux(muxer, demuxed(&ports)).await;
        assert_commented_film("mp4", &demux_mp4(mp4).await);
    }
}

fn demuxed(ports: &[Vec<PipelinePacket>; 2]) -> Vec<Vec<PipelinePacket>> {
    ports
        .iter()
        .map(|packets| packets.iter().map(PipelinePacket::share).collect())
        .collect()
}

#[tokio::test]
async fn the_element_s_own_tags_win_then_the_first_input_s() {
    let film: &[Tag] = &[title("Film"), artist("Director")];
    let song: &[Tag] = &[title("Song"), artist("Singer"), Tag::Album("Record".into())];
    let inputs = || {
        vec![
            tagged(VIDEO, &[(film, TagScope::Global)]),
            tagged(AUDIO, &[(song, TagScope::Global)]),
        ]
    };
    let own = || tags(&[title("Mine")]);
    let mkv = mux(MkvMuxN::new(2).with_tags(own()), inputs()).await;
    let mp4 = mux(Mp4MuxN::new(2).with_tags(own()), inputs()).await;
    let flv = mux(FlvMuxN::new(2).with_tags(own()), inputs()).await;
    let mut flv_demuxer = FlvDemuxN::new(&forwardable_ports(&flv));
    for ports in [
        demux_mkv(mkv).await,
        demux_mp4(mp4).await,
        demux(&mut flv_demuxer, ByteStreamEncoding::Flv, flv).await,
    ] {
        let written = &opening_tags(&ports[VIDEO])[0].0;
        assert_eq!(written.len(), 3, "{written:?}");
        for expected in [
            title("Mine"),
            artist("Director"),
            Tag::Album("Record".into()),
        ] {
            assert!(written.tags().contains(&expected), "{written:?}");
        }
    }
}

#[tokio::test]
async fn a_later_list_of_an_input_replaces_the_keys_it_sets() {
    let mkv = mux(
        MkvMuxN::new(1),
        vec![tagged(
            VIDEO,
            &[
                (&[title("Old"), artist("Someone")], TagScope::Global),
                (&[title("New")], TagScope::Global),
            ],
        )],
    )
    .await;
    let ports = demux_mkv(mkv).await;
    let (written, _) = &opening_tags(&ports[VIDEO])[0];
    assert_eq!(*written, tags(&[artist("Someone"), title("New")]));
}

#[tokio::test]
async fn mpegtsmux_names_the_service_and_the_language_from_the_stream() {
    let ts = mux(TsMux::new(2), commented_film()).await;
    let mut demuxer = TsDemuxN::new(vec![TsStream::H264, TsStream::Aac]);
    let ports = demux(&mut demuxer, ByteStreamEncoding::MpegTs, ts).await;
    let audio = opening_tags(&ports[AUDIO]);
    assert!(audio.contains(&(tags(&[french()]), TagScope::Stream)));
    assert!(audio.contains(&(tags(&[title("Film")]), TagScope::Global)));
}

#[tokio::test]
async fn mpegtsmux_writes_only_the_last_language_of_an_input() {
    use g2g_plugins::mpegts::{TsDemuxer, TsPacketSplitter};

    const ISO_639_ENGLISH: [u8; 6] = [0x0A, 4, b'e', b'n', b'g', 0];
    let language = |code: &str| PipelinePacket::Tags {
        tags: tags(&[Tag::Language(code.into())]),
        scope: TagScope::Stream,
    };
    let mut muxer = TsMux::new(2);
    for port in [VIDEO, AUDIO] {
        muxer.configure_pipeline(port, &caps_of(port)).unwrap();
    }
    let [mut video, mut audio] = [VIDEO, AUDIO].map(|port| stream_of(port).into_iter());
    let mut file = WrittenFile::default();
    // the first audio frame builds the tables, and each tag list after it goes into them
    let packets = [
        (AUDIO, language("eng")),
        (AUDIO, audio.next().unwrap()),
        (AUDIO, language("fra")),
        (VIDEO, language("deu")),
        (VIDEO, video.next().unwrap()),
        (AUDIO, PipelinePacket::Eos),
        (VIDEO, PipelinePacket::Eos),
    ];
    for (port, packet) in packets {
        muxer.process(port, packet, &mut file).await.unwrap();
    }
    let mut demuxer = TsDemuxer::new();
    TsPacketSplitter::new().push(&file.0, &mut demuxer);
    let languages: Vec<Option<&str>> = demuxer
        .streams()
        .iter()
        .map(|stream| stream.language_code())
        .collect();
    assert_eq!(languages, [Some("deu"), Some("fra")]);
    let written = |descriptor: &[u8]| file.0.windows(6).any(|window| window == descriptor);
    assert!(!written(&ISO_639_ENGLISH));
}

#[tokio::test]
async fn oggmux_writes_the_stream_tags_into_a_comment_header_it_makes() {
    let mut muxer = OggMuxN::new(1);
    muxer
        .configure_pipeline(
            0,
            &Caps::Audio {
                format: AudioFormat::Opus,
                channels: 2,
                sample_rate: 48_000,
                channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
            },
        )
        .unwrap();
    const CELT_20_MS_STEREO: &[u8] = &[0xFC, 0x01, 0x02, 0x03];
    let mut file = WrittenFile::default();
    for packet in [
        PipelinePacket::Tags {
            tags: tags(&[title("Song")]),
            scope: TagScope::Stream,
        },
        frame(CELT_20_MS_STEREO.to_vec(), 0),
        PipelinePacket::Eos,
    ] {
        muxer.process(0, packet, &mut file).await.unwrap();
    }
    let has = |wanted: &[u8]| file.0.windows(wanted.len()).any(|window| window == wanted);
    assert!(has(b"OpusTags") && has(b"TITLE=Song"));
}

#[tokio::test]
async fn id3v2mux_rewrites_the_tag_id3demux_took_out() {
    const PAYLOAD: &[u8] = &[0xAB; 300];
    let caps = tagged_av::caps_of(AUDIO);
    let mut writer = Id3V2Mux::new();
    writer.configure_pipeline(&caps).unwrap();
    let mut file = WrittenFile::default();
    for packet in [
        PipelinePacket::Tags {
            tags: tags(&[title("Song"), artist("Someone")]),
            scope: TagScope::Stream,
        },
        frame(PAYLOAD.to_vec(), 0),
        PipelinePacket::Eos,
    ] {
        writer.process(packet, &mut file).await.unwrap();
    }

    let mut reader = Id3Demux::new();
    reader.configure_pipeline(&caps).unwrap();
    let mut received = Ports::default();
    for packet in [frame(file.0, 0), PipelinePacket::Eos] {
        reader.process(packet, &mut received).await.unwrap();
    }
    assert_eq!(
        opening_tags(&received.0[0]),
        [(tags(&[title("Song"), artist("Someone")]), TagScope::Stream)]
    );
}

#[tokio::test]
async fn every_file_of_splitmuxsink_has_the_tags() {
    let dir = std::env::temp_dir().join(format!("g2g-m3041-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let pattern = dir.join("clip%d.mp4").to_string_lossy().into_owned();
    const EVERY_KEYFRAME_NS: u64 = 1;
    let mut sink = SplitMuxSink::new(pattern).with_max_size_time(EVERY_KEYFRAME_NS);
    sink.configure_pipeline(&tagged_av::caps_of(VIDEO)).unwrap();
    let film: &[Tag] = &[title("Film")];
    let mut packets = tagged(VIDEO, &[(film, TagScope::Global)]);
    packets.push(PipelinePacket::Eos);
    for packet in packets {
        sink.process(packet, &mut WrittenFile::default())
            .await
            .unwrap();
    }
    assert!(sink.files_written() > 1);
    for index in 0..sink.files_written() {
        let file = std::fs::read(dir.join(format!("clip{index}.mp4"))).unwrap();
        let ports = demux_mp4(file).await;
        assert_eq!(
            opening_tags(&ports[VIDEO]),
            [(tags(film), TagScope::Global)],
            "clip{index}"
        );
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
