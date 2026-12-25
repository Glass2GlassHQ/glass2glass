// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "wgpu")]

use std::path::PathBuf;
use std::time::{Duration, Instant};

use g2g_player::{
    LoadOptions, Media, Player, SoftwareRenderContext, SoftwareTarget, WgpuRenderContext,
};
use g2g_plugins::gpu::{read_texture_plane, whole_texture, GpuContext};

#[path = "../../g2g-plugins/tests/common/hdr_colour.rs"]
mod hdr_colour;
#[path = "../../g2g-plugins/tests/common/hdr_curves.rs"]
mod hdr_curves;

use hdr_colour::{bt2020_rgb, sdr_codes, HdrTransfer};

const PQ_PEAK_NITS: f64 = 1000.0;
const FRAME_TIMEOUT: Duration = Duration::from_secs(20);
const RGBA_BYTES_PER_PIXEL: u32 = 4;
const WIDTH: u32 = 16;
const HEIGHT: u32 = 16;
// the 8-bit neighbour of PQ reference white, 573 at 10 bits
const GREY: [u16; 3] = [143, 128, 128];
const GPU_TOLERANCE: i32 = 1;
const SOFTWARE_TOLERANCE: i32 = 2;

const SIGNALS: [(&str, HdrTransfer); 2] = [
    (
        "bt2100-pq",
        HdrTransfer::Pq {
            peak_nits: PQ_PEAK_NITS,
        },
    ),
    ("bt2100-hlg", HdrTransfer::Hlg),
];

fn target(context: &GpuContext, width: u32, height: u32) -> wgpu::Texture {
    context.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("m3430-target"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

fn wgpu_pixels(
    render: &mut WgpuRenderContext,
    context: &GpuContext,
    texture: &wgpu::Texture,
) -> Vec<u8> {
    render.render(texture).unwrap();
    read_texture_plane(
        &context.device,
        &context.queue,
        texture,
        wgpu::TextureAspect::All,
        whole_texture(texture.width(), texture.height()),
        RGBA_BYTES_PER_PIXEL,
    )
    .unwrap()
}

fn first_picture(mut draw: impl FnMut() -> Vec<u8>) -> Vec<u8> {
    let deadline = Instant::now() + FRAME_TIMEOUT;
    loop {
        let pixels = draw();
        if pixels
            .chunks(RGBA_BYTES_PER_PIXEL as usize)
            .any(|pixel| pixel[..3] != [0; 3])
        {
            return pixels;
        }
        assert!(
            Instant::now() < deadline,
            "no picture within {FRAME_TIMEOUT:?}"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn assert_near(pixel: &[u8], expected: [i32; 3], tolerance: i32) {
    for (&got, want) in pixel.iter().zip(expected) {
        assert!(
            (i32::from(got) - want).abs() <= tolerance,
            "drew {:?}, expected {expected:?}",
            &pixel[..3]
        );
    }
}

fn grey_nv12(name: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("m3430-{name}-{}.nv12", std::process::id()));
    let [y, cb, cr] = GREY.map(|code| code as u8);
    let pixels = (WIDTH * HEIGHT) as usize;
    let mut bytes = vec![y; pixels];
    bytes.extend([cb, cr].repeat(pixels / 4));
    std::fs::write(&path, bytes).unwrap();
    path
}

fn load_as(player: &Player, path: &std::path::Path, colorimetry: &str) {
    player
        .load(
            Media::LaunchLine(&format!(
                "filesrc location={} ! rawvideoparse format=nv12 width={WIDTH} height={HEIGHT} \
                 ! capssetter caps=\"video/x-raw,colorimetry={colorimetry}\" ! playervideosink",
                path.display()
            )),
            LoadOptions::default(),
        )
        .unwrap();
}

#[test]
fn a_software_target_shows_an_hdr_grey_as_its_tone_mapped_code() {
    let path = grey_nv12("software");
    for (colorimetry, transfer) in SIGNALS {
        let player = Player::new();
        let mut render = SoftwareRenderContext::new(&player);
        load_as(&player, &path, colorimetry);
        let pixels = first_picture(|| {
            let mut pixels = vec![0; (WIDTH * HEIGHT * RGBA_BYTES_PER_PIXEL) as usize];
            render
                .render(SoftwareTarget::new(&mut pixels, WIDTH, HEIGHT))
                .unwrap();
            pixels
        });
        player.stop();
        let expected = sdr_codes(bt2020_rgb(GREY, 8), transfer);
        assert_near(&pixels, expected, SOFTWARE_TOLERANCE);
    }
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn a_wgpu_target_shows_an_hdr_grey_as_its_tone_mapped_code() {
    let Ok(context) = pollster::block_on(GpuContext::headless()) else {
        eprintln!("no wgpu adapter; skipping the uploaded HDR frame test");
        return;
    };
    let path = grey_nv12("wgpu");
    let texture = target(&context, WIDTH, HEIGHT);
    for (colorimetry, transfer) in SIGNALS {
        let player = Player::new();
        let mut render = WgpuRenderContext::new(&player, context.clone());
        load_as(&player, &path, colorimetry);
        let pixels = first_picture(|| wgpu_pixels(&mut render, &context, &texture));
        player.stop();
        assert_near(
            &pixels,
            sdr_codes(bt2020_rgb(GREY, 8), transfer),
            GPU_TOLERANCE,
        );
    }
    std::fs::remove_file(&path).unwrap();
}

#[cfg(feature = "vulkan-video")]
mod vulkan_decoded {
    use super::*;

    const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../g2g-plugins/tests/fixtures");
    const DECODED_TOLERANCE: i32 = 2;

    struct Patch {
        position: (u32, u32),
        ycbcr: [u16; 3],
    }

    fn assert_first_picture(
        clip: &str,
        (width, height): (u32, u32),
        transfer: HdrTransfer,
        patches: &[Patch],
    ) {
        let (player, context) = match Player::with_gpu_decode() {
            Ok(opened) => opened,
            Err(error) => {
                eprintln!("no Vulkan Video device ({error:?}); skipping {clip}");
                return;
            }
        };
        let mut render = WgpuRenderContext::new(&player, context.clone());
        player
            .load(
                Media::Uri(&format!("file://{FIXTURES}/{clip}")),
                LoadOptions {
                    pause: Some(true),
                    ..LoadOptions::default()
                },
            )
            .unwrap();
        let texture = target(&context, width, height);
        let pixels = first_picture(|| wgpu_pixels(&mut render, &context, &texture));
        player.stop();
        for Patch {
            position: (x, y),
            ycbcr,
        } in patches
        {
            let start = ((y * width + x) * RGBA_BYTES_PER_PIXEL) as usize;
            let expected = sdr_codes(bt2020_rgb(*ycbcr, 10), transfer);
            assert_near(&pixels[start..], expected, DECODED_TOLERANCE);
        }
    }

    // the first frame of both clips in the middle of flat colour bars, from ffmpeg -pix_fmt yuv420p10le
    const BARS: [Patch; 5] = [
        Patch {
            position: (56, 120),
            ycbcr: [324, 360, 959],
        },
        Patch {
            position: (120, 152),
            ycbcr: [580, 216, 135],
        },
        Patch {
            position: (280, 56),
            ycbcr: [840, 64, 583],
        },
        Patch {
            position: (408, 280),
            ycbcr: [164, 959, 441],
        },
        Patch {
            position: (600, 56),
            ycbcr: [680, 664, 65],
        },
    ];

    #[test]
    fn a_pq_texture_without_metadata_is_tone_mapped_from_1000_nits() {
        let transfer = HdrTransfer::Pq {
            peak_nits: PQ_PEAK_NITS,
        };
        assert_first_picture("h265_640x480_pq.hevc", (640, 480), transfer, &BARS);
    }

    #[test]
    fn an_hlg_texture_is_tone_mapped() {
        assert_first_picture("h265_640x480_hlg.hevc", (640, 480), HdrTransfer::Hlg, &BARS);
    }

    #[test]
    fn a_pq_texture_is_tone_mapped_from_its_mastering_peak() {
        let grey = Patch {
            position: (160, 120),
            ycbcr: [700, 512, 512],
        };
        let mastering_peak = HdrTransfer::Pq { peak_nits: 4000.0 };
        let from_the_default = sdr_codes(
            bt2020_rgb(grey.ycbcr, 10),
            HdrTransfer::Pq {
                peak_nits: PQ_PEAK_NITS,
            },
        );
        let from_the_metadata = sdr_codes(bt2020_rgb(grey.ycbcr, 10), mastering_peak);
        assert!(from_the_default[0] - from_the_metadata[0] > 2 * DECODED_TOLERANCE);
        assert_first_picture(
            "h265_320x240_pq_4000_nits.hevc",
            (320, 240),
            mastering_peak,
            &[grey],
        );
    }
}
