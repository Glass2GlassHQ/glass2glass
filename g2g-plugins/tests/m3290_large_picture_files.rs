// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(
    feature = "multi-thread",
    any(target_os = "linux", target_os = "macos", windows),
    feature = "ffmpeg-long-tail"
))]

#[path = "common/launch.rs"]
mod launch;

use std::path::{Path, PathBuf};

use launch::{file_uri, launch_path, try_launch};

// more than two of the 64 KiB buffers of `filesrc`
const WIDTH: usize = 256;
const HEIGHT: usize = 200;
const RGB_BYTES: usize = 3;

fn picture(seed: usize) -> Vec<u8> {
    let bytes = 0..WIDTH * HEIGHT * RGB_BYTES;
    bytes.map(|at| ((at * 7 + seed) % 251) as u8).collect()
}

fn swap_red_and_blue(rgb: &[u8]) -> Vec<u8> {
    let pixels = rgb.chunks(RGB_BYTES);
    pixels
        .flat_map(|pixel| [pixel[2], pixel[1], pixel[0]])
        .collect()
}

// `file_size` is the header's claim
fn bmp_claiming(rgb: &[u8], file_size: u32) -> Vec<u8> {
    const PIXELS_OFFSET: u32 = 54;
    let mut file = b"BM".to_vec();
    file.extend(file_size.to_le_bytes());
    file.extend([0; 4]);
    file.extend(PIXELS_OFFSET.to_le_bytes());
    file.extend(40u32.to_le_bytes());
    file.extend((WIDTH as i32).to_le_bytes());
    // rows from the top
    file.extend((-(HEIGHT as i32)).to_le_bytes());
    file.extend([1, 0, 24, 0]);
    file.resize(PIXELS_OFFSET as usize, 0);
    file.extend(swap_red_and_blue(rgb));
    file
}

fn bmp(rgb: &[u8]) -> Vec<u8> {
    bmp_claiming(rgb, 54 + rgb.len() as u32)
}

// one strip behind the header, then the directory
fn tiff(rgb: &[u8]) -> Vec<u8> {
    const HEADER_LEN: u32 = 8;
    let directory_at = HEADER_LEN + rgb.len() as u32;
    let bits_at = directory_at + 2 + 10 * 12 + 4;
    let mut file = b"II*\0".to_vec();
    file.extend(directory_at.to_le_bytes());
    file.extend(rgb);
    let entries: [(u16, u16, u32, u32); 10] = [
        (256, 4, 1, WIDTH as u32),
        (257, 4, 1, HEIGHT as u32),
        (258, 3, 3, bits_at),
        (259, 3, 1, 1),
        (262, 3, 1, 2),
        (273, 4, 1, HEADER_LEN),
        (277, 3, 1, 3),
        (278, 4, 1, HEIGHT as u32),
        (279, 4, 1, rgb.len() as u32),
        (284, 3, 1, 1),
    ];
    file.extend((entries.len() as u16).to_le_bytes());
    for (tag, kind, count, value) in entries {
        file.extend(tag.to_le_bytes());
        file.extend(kind.to_le_bytes());
        file.extend(count.to_le_bytes());
        file.extend(value.to_le_bytes());
    }
    file.extend([0; 4]);
    file.extend([8, 0, 8, 0, 8, 0]);
    file
}

fn dpx(rgb: &[u8]) -> Vec<u8> {
    const PIXELS_OFFSET: usize = 2048;
    let mut file = vec![0; PIXELS_OFFSET];
    let mut put = |at: usize, value: u32| file[at..at + 4].copy_from_slice(&value.to_be_bytes());
    put(4, PIXELS_OFFSET as u32);
    put(16, (PIXELS_OFFSET + rgb.len()) as u32);
    put(772, WIDTH as u32);
    put(776, HEIGHT as u32);
    file[..4].copy_from_slice(b"SDPX");
    file[8..12].copy_from_slice(b"V1.0");
    // one element
    file[771] = 1;
    // RGB, 8 bits
    file[800] = 50;
    file[803] = 8;
    file.extend(rgb);
    file
}

fn write(name: &str, bytes: &[u8]) -> PathBuf {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("m3290-{name}"));
    std::fs::write(&path, bytes).unwrap();
    path
}

async fn decoded(source: &str) -> Vec<Vec<u8>> {
    let line = format!("{source} ! videoconvert ! video/x-raw,format=RGB");
    try_launch(&line).await.unwrap()
}

async fn decoded_file(path: &Path) -> Vec<Vec<u8>> {
    decoded(&format!(
        "filesrc location={} ! decodebin",
        launch_path(path)
    ))
    .await
}

#[tokio::test]
async fn a_picture_file_of_several_buffers_decodes() {
    let rgb = picture(0);
    for (name, file) in [
        ("whole.bmp", bmp(&rgb)),
        ("whole.tif", tiff(&rgb)),
        ("whole.dpx", dpx(&rgb)),
    ] {
        let path = write(name, &file);
        assert!(decoded_file(&path).await == [rgb.clone()], "{name}");
    }
}

#[tokio::test]
async fn a_picture_file_is_typed_by_its_content() {
    let rgb = picture(1);
    for (name, file) in [
        ("typed-bmp", bmp(&rgb)),
        ("typed-tif", tiff(&rgb)),
        ("typed-dpx", dpx(&rgb)),
    ] {
        let uri = file_uri(&write(name, &file));
        let pictures = decoded(&format!("uridecodebin uri={uri}")).await;
        assert!(pictures == [rgb.clone()], "{name}");
    }
}

#[tokio::test]
async fn pictures_behind_each_other_decode_one_by_one() {
    let (first, second) = (picture(2), picture(3));
    for (name, files) in [
        ("two.bmp", [bmp(&first), bmp(&second)].concat()),
        ("two.dpx", [dpx(&first), dpx(&second)].concat()),
        (
            "newline.tif",
            [tiff(&first), b"\n".to_vec(), tiff(&second)].concat(),
        ),
    ] {
        let pictures = decoded_file(&write(name, &files)).await;
        assert!(pictures == [first.clone(), second.clone()], "{name}");
    }
}

#[tokio::test]
async fn a_wrong_file_size_in_the_header_does_not_lose_the_picture() {
    let rgb = picture(4);
    for (name, file_size) in [("short.bmp", 54), ("long.bmp", u32::MAX)] {
        let path = write(name, &bmp_claiming(&rgb, file_size));
        assert!(decoded_file(&path).await == [rgb.clone()], "{name}");
    }
}
