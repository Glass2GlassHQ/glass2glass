// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(target_os = "windows", feature = "d3d12-decode"))]

#[path = "common/annexb.rs"]
mod annexb;
mod decode_ref;
#[path = "common/decoded_texture.rs"]
mod decoded_texture;
#[path = "common/hardware_decode.rs"]
mod hardware_decode;
#[path = "common/ivf.rs"]
mod ivf;

use decoded_texture::{decoded_texture, read_texture};
use g2g_core::memory::MemoryDomainKind;
use g2g_core::runtime::{block_on, SelectionContext};
use g2g_core::{
    AsyncElement, Caps, Dim, G2gError, PipelinePacket, PropError, PropValue, RawVideoFormat,
    VideoCodec,
};
use g2g_plugins::d3d12videodec::{D3D12Av1Dec, D3D12Backend, D3D12DecodeSupport, D3D12VideoError};
use g2g_plugins::hardwaredec::Av1;
use g2g_plugins::registry::default_registry;
use hardware_decode::{
    assert_system_output_matches_reference, compressed_caps, decode, decode_stream, system_frame,
    system_frames, system_frames_of, Collect, Fixture, EIGHT_BIT, TEN_BIT,
};

const PLAIN: Fixture = Fixture {
    name: "av1_640x480.obu",
    stream: include_bytes!("fixtures/av1_640x480.obu"),
    picture: (640, 480),
    bit_depth: EIGHT_BIT,
};

const TEN_BIT_COLOR: Fixture = Fixture {
    name: "av1_640x480_10bit.obu",
    stream: include_bytes!("fixtures/av1_640x480_10bit.obu"),
    picture: (640, 480),
    bit_depth: TEN_BIT,
};

const TILES: Fixture = Fixture {
    name: "av1_640x480_tiles2x2.obu",
    stream: include_bytes!("fixtures/av1_640x480_tiles2x2.obu"),
    picture: (640, 480),
    bit_depth: EIGHT_BIT,
};

// alt-ref frames that a later show_existing_frame displays
const SHOW_EXISTING: Fixture = Fixture {
    name: "av1_640x480_showexisting.obu",
    stream: include_bytes!("fixtures/av1_640x480_showexisting.obu"),
    picture: (640, 480),
    bit_depth: EIGHT_BIT,
};

const LOOP_RESTORATION: Fixture = Fixture {
    name: "av1_640x480_looprestore.obu",
    stream: include_bytes!("fixtures/av1_640x480_looprestore.obu"),
    picture: (640, 480),
    bit_depth: EIGHT_BIT,
};

const GLOBAL_MOTION: Fixture = Fixture {
    name: "av1_320x180_globalmotion.obu",
    stream: include_bytes!("fixtures/av1_320x180_globalmotion.obu"),
    picture: (320, 180),
    bit_depth: EIGHT_BIT,
};

// inter frames coded eight thirteenths as wide, and show_existing_frame
const SUPERRES: Fixture = Fixture {
    name: "av1_320x192_superres.obu",
    stream: include_bytes!("fixtures/av1_320x192_superres.obu"),
    picture: (320, 192),
    bit_depth: EIGHT_BIT,
};

const ODD_SIZE: Fixture = Fixture {
    name: "av1_321x181.obu",
    stream: include_bytes!("fixtures/av1_321x181.obu"),
    picture: (321, 181),
    bit_depth: EIGHT_BIT,
};

const ODD_SIZE_TEN_BIT: Fixture = Fixture {
    name: "av1_321x181_10bit.obu",
    stream: include_bytes!("fixtures/av1_321x181_10bit.obu"),
    picture: (321, 181),
    bit_depth: TEN_BIT,
};

const GRAIN: Fixture = Fixture {
    name: "av1_640x480_filmgrain.obu",
    stream: include_bytes!("fixtures/av1_640x480_filmgrain.obu"),
    picture: (640, 480),
    bit_depth: EIGHT_BIT,
};

const GRAIN_TEST_VECTOR: Fixture = Fixture {
    name: "av1_320x180_filmgrain_test1.obu",
    stream: include_bytes!("fixtures/av1_320x180_filmgrain_test1.obu"),
    picture: (320, 180),
    bit_depth: EIGHT_BIT,
};

const GRAIN_TEN_BIT: Fixture = Fixture {
    name: "av1_320x180_10bit_filmgrain_test1.obu",
    stream: include_bytes!("fixtures/av1_320x180_10bit_filmgrain_test1.obu"),
    picture: (320, 180),
    bit_depth: TEN_BIT,
};

const GRAIN_ODD_SIZE: Fixture = Fixture {
    name: "av1_321x181_filmgrain.obu",
    stream: include_bytes!("fixtures/av1_321x181_filmgrain.obu"),
    picture: (321, 181),
    bit_depth: EIGHT_BIT,
};

const FIXTURES: [Fixture; 13] = [
    PLAIN,
    TEN_BIT_COLOR,
    TILES,
    SHOW_EXISTING,
    LOOP_RESTORATION,
    GLOBAL_MOTION,
    SUPERRES,
    ODD_SIZE,
    ODD_SIZE_TEN_BIT,
    GRAIN,
    GRAIN_TEST_VECTOR,
    GRAIN_TEN_BIT,
    GRAIN_ODD_SIZE,
];

// libtest runs these in parallel and concurrent device creation crashes some drivers
static GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn on_a_d3d12_gpu(test: impl FnOnce()) {
    let _gpu = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    match &D3D12DecodeSupport::get().av1 {
        Ok(()) => test(),
        Err(D3D12VideoError::NoD3D12Adapter) => {
            eprintln!("skipping: no D3D12 adapter with NV12 textures");
        }
        Err(D3D12VideoError::DecodeUnsupported(missing)) => {
            eprintln!("skipping: the adapter has no {missing}");
        }
        Err(error) => panic!("probe D3D12 AV1 decode: {error:?}"),
    }
}

#[test]
fn system_output_is_bit_exact_in_display_order() {
    on_a_d3d12_gpu(|| {
        for fixture in &FIXTURES {
            assert_system_output_matches_reference::<D3D12Backend<Av1>>(fixture);
        }
    });
}

// the frames of each temporal unit, whose sizes can differ from the sequence's
fn decode_ivf(name: &str, file: &[u8], shown_size: (u32, u32)) {
    let temporal_units = ivf::ivf_frames(file).concat();
    let frames =
        system_frames_of::<D3D12Backend<Av1>>(name, &temporal_units, shown_size, EIGHT_BIT);
    let planar: Vec<Vec<u8>> = frames
        .iter()
        .map(|frame| decode_ref::two_plane_to_planar(frame, EIGHT_BIT, shown_size))
        .collect();
    decode_ref::assert_frames_match_reference(&planar, RawVideoFormat::I420, shown_size, name);
}

#[test]
fn the_highest_spatial_layer_is_shown_at_its_size() {
    on_a_d3d12_gpu(|| {
        decode_ivf(
            "av1-1-b8-22-svc-L2T2_2tu.ivf",
            include_bytes!("fixtures/av1-1-b8-22-svc-L2T2_2tu.ivf"),
            (1280, 720),
        );
    });
}

// a 640x384 key frame, then 427x256 frames that predict from it
#[test]
fn frames_smaller_than_their_references_go_out_at_their_own_size() {
    const NAME: &str = "av1_640x384_resize.obu";
    const SEQUENCE_SIZE: (u32, u32) = (640, 384);
    const RESIZED: (u32, u32) = (427, 256);
    on_a_d3d12_gpu(|| {
        let (_decoder, collect, decoded) = decode_stream::<D3D12Backend<Av1>>(
            include_bytes!("fixtures/av1_640x384_resize.obu"),
            SEQUENCE_SIZE,
            MemoryDomainKind::System,
        );
        decoded.expect("decode stream");
        let mut sizes = Vec::new();
        let mut planar = Vec::new();
        for packet in &collect.packets {
            match packet {
                PipelinePacket::CapsChanged(Caps::RawVideo {
                    width: Dim::Fixed(width),
                    height: Dim::Fixed(height),
                    ..
                }) => sizes.push((*width, *height)),
                PipelinePacket::DataFrame(frame) => {
                    let size = *sizes.last().expect("caps before the first frame");
                    let bytes = frame.domain.as_system_slice().expect("system frame");
                    planar.extend(decode_ref::two_plane_to_planar(bytes, EIGHT_BIT, size));
                }
                _ => {}
            }
        }
        assert_eq!(sizes, [SEQUENCE_SIZE, RESIZED]);
        if let Some(reference) = decode_ref::reference_yuv(NAME) {
            assert!(
                planar == reference,
                "{NAME} differs from the software decode"
            );
            eprintln!("{NAME}: {} bytes bit-exact", planar.len());
        }
    });
}

#[test]
fn a_ten_bit_picture_reaches_wgpu_in_its_decode_texture() {
    on_a_d3d12_gpu(|| {
        let expected = system_frames::<D3D12Backend<Av1>>(&GRAIN_TEN_BIT);
        let (_decoder, collect, decoded) =
            decode::<D3D12Backend<Av1>>(&GRAIN_TEN_BIT, MemoryDomainKind::WgpuTexture);
        decoded.expect("decode stream");
        let frames = collect.into_frames();
        assert_eq!(frames.len(), expected.len());
        for (index, (frame, expected)) in frames.iter().zip(&expected).enumerate() {
            let texture = decoded_texture(frame);
            assert_eq!(texture.texture().format(), wgpu::TextureFormat::P010);
            assert!(
                &read_texture(texture, GRAIN_TEN_BIT.picture) == expected,
                "frame {index}: the texture differs from the system output"
            );
        }
    });
}

#[cfg(feature = "wgpu-sink")]
#[test]
fn wgpusink_renders_the_decoded_textures_on_the_decode_device() {
    on_a_d3d12_gpu(|| {
        for fixture in [ODD_SIZE, GRAIN_TEN_BIT] {
            decoded_texture::render_matches_upload::<Av1>(&fixture);
        }
    });
}

fn decode_chain(picture: (u32, u32), preferred_memory: MemoryDomainKind) -> Vec<&'static str> {
    default_registry()
        .autoplug_names_with(
            &compressed_caps(VideoCodec::Av1, picture),
            &|caps| matches!(caps, Caps::RawVideo { .. }),
            4,
            SelectionContext {
                preferred_memory,
                prefer_hardware: false,
            },
        )
        .expect("a decode chain exists")
}

#[test]
fn a_texture_consumer_autoplugs_it() {
    on_a_d3d12_gpu(|| {
        let chain = decode_chain(PLAIN.picture, MemoryDomainKind::WgpuTexture);
        assert!(chain.contains(&"d3d12av1dec"), "{chain:?}");
    });
}

// no GPU, or one that decodes nothing this small
#[cfg(feature = "rav1d")]
#[test]
fn a_stream_the_gpu_cannot_decode_goes_to_the_software_decoder() {
    const TINY: (u32, u32) = (16, 16);
    if D3D12Av1Dec::accepts_input(&compressed_caps(VideoCodec::Av1, TINY)) {
        eprintln!("skipping: this GPU decodes every size");
        return;
    }
    for memory in [MemoryDomainKind::System, MemoryDomainKind::WgpuTexture] {
        let chain = decode_chain(TINY, memory);
        assert!(chain.contains(&"rav1ddec"), "{memory:?}: {chain:?}");
        assert!(!chain.contains(&"d3d12av1dec"), "{memory:?}: {chain:?}");
    }
}

#[test]
fn a_flush_resumes_bit_exact_from_the_next_keyframe() {
    on_a_d3d12_gpu(|| {
        let clean = system_frames::<D3D12Backend<Av1>>(&SHOW_EXISTING);
        let (mut decoder, mut collect, decoded) =
            decode::<D3D12Backend<Av1>>(&SHOW_EXISTING, MemoryDomainKind::System);
        decoded.expect("decode stream");
        block_on(decoder.process(PipelinePacket::Flush, &mut collect)).expect("flush");
        let mut resumed = Collect::default();
        block_on(decoder.process(
            PipelinePacket::DataFrame(system_frame(SHOW_EXISTING.stream)),
            &mut resumed,
        ))
        .expect("decode after the flush");
        block_on(decoder.process(PipelinePacket::Eos, &mut resumed)).expect("eos");
        assert!(resumed.into_system_bytes() == clean);
    });
}

#[test]
fn decodebin_offers_it_for_av1_on_a_d3d12_gpu() {
    on_a_d3d12_gpu(|| {
        assert!(D3D12Av1Dec::accepts_input(&compressed_caps(
            VideoCodec::Av1,
            PLAIN.picture
        )));
    });
}

// the decode device outlives the refusal, which an undersized decode would not leave it
#[test]
fn a_size_the_gpu_cannot_decode_is_refused_and_left_to_other_decoders() {
    on_a_d3d12_gpu(|| {
        const TINY: (u32, u32) = (16, 16);
        const NVIDIA_VENDOR_ID: u32 = 0x10de;
        let plain = decode::<D3D12Backend<Av1>>(&PLAIN, MemoryDomainKind::System).0;
        let gpu = plain.gpu_context().expect("an open device");
        if gpu.adapter.get_info().vendor != NVIDIA_VENDOR_ID {
            eprintln!("skipping: only NVIDIA's sizes are known");
            return;
        }
        assert!(!D3D12Av1Dec::accepts_input(&compressed_caps(
            VideoCodec::Av1,
            TINY
        )));
        let tiny = ivf::ivf_frames(include_bytes!("fixtures/av1-1-b8-01-size-16x16.ivf")).concat();
        let small_frames =
            ivf::ivf_frames(include_bytes!("fixtures/av1_192x192_coded_96x96.ivf")).concat();
        for stream in [tiny, small_frames] {
            let (_, _, decoded) =
                decode_stream::<D3D12Backend<Av1>>(&stream, TINY, MemoryDomainKind::System);
            assert_eq!(decoded, Err(G2gError::CapsMismatch));
        }
        assert_system_output_matches_reference::<D3D12Backend<Av1>>(&PLAIN);
    });
}

#[test]
fn av1_has_no_low_latency_property() {
    let mut decoder = D3D12Av1Dec::new();
    assert!(decoder.properties().is_empty());
    assert_eq!(
        decoder.set_property("low-latency", PropValue::Bool(true)),
        Err(PropError::Unknown)
    );
}
