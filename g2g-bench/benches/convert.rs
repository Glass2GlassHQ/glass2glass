// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Benchmarks for the raw-video frame-convert hot path: the per-pixel
//! `videoconvert::convert` dispatch a software pipeline runs on every frame.
//! Guards regressions in the conversion inner loops (RGBA<->NV12/I420 and the
//! NV12<->I420 chroma repack) at 1080p.
//!
//! Run with `cargo xtask bench` (or `cargo bench --manifest-path
//! g2g-bench/Cargo.toml --bench convert`).

use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};

use g2g_core::{Colorimetry, RawVideoFormat};
use g2g_plugins::videoconvert::convert;
use g2g_plugins::videoscale::{scale, ScaleMethod};

const W: usize = 1920;
const H: usize = 1080;

/// A source buffer big enough for any of the formats benched (RGBA is the
/// largest at 4 bytes/px).
fn src_buf() -> Vec<u8> {
    let mut v = vec![0u8; W * H * 4];
    // A non-uniform pattern so the compiler can't fold the conversion away.
    for (i, b) in v.iter_mut().enumerate() {
        *b = (i % 251) as u8;
    }
    v
}

fn bench_convert(c: &mut Criterion) {
    let src = src_buf();
    let mut group = c.benchmark_group("videoconvert_1080p");
    // One "element" per benchmark is one frame; report pixels/s.
    group.throughput(Throughput::Elements((W * H) as u64));

    let cases = [
        ("rgba_to_nv12", RawVideoFormat::Rgba8, RawVideoFormat::Nv12),
        ("rgba_to_i420", RawVideoFormat::Rgba8, RawVideoFormat::I420),
        ("nv12_to_rgba", RawVideoFormat::Nv12, RawVideoFormat::Rgba8),
        ("nv12_to_i420", RawVideoFormat::Nv12, RawVideoFormat::I420),
    ];
    for (name, from, to) in cases {
        group.bench_function(name, |b| {
            b.iter(|| {
                convert(
                    black_box(&src),
                    black_box(from),
                    black_box(to),
                    W,
                    H,
                    Colorimetry::UNKNOWN,
                )
            })
        });
    }
    group.finish();
}

struct ScaleCase {
    name: &'static str,
    format: RawVideoFormat,
    input: (usize, usize),
    output: (usize, usize),
}

const SCALE_CASES: [ScaleCase; 3] = [
    // decoded video scaled to the STM32MP257 EV1 panel
    ScaleCase {
        name: "videoscale_720p_to_576p",
        format: RawVideoFormat::Nv12,
        input: (1280, 720),
        output: (1024, 576),
    },
    // what g2g-player's software renderer scales
    ScaleCase {
        name: "videoscale_rgba_1080p_to_4k",
        format: RawVideoFormat::Rgba8,
        input: (W, H),
        output: (3840, 2160),
    },
    ScaleCase {
        name: "videoscale_rgba_1080p_to_540p",
        format: RawVideoFormat::Rgba8,
        input: (W, H),
        output: (960, 540),
    },
];

fn bench_scale(c: &mut Criterion) {
    let src = src_buf();
    let methods = [
        ("bilinear", ScaleMethod::Bilinear),
        ("lanczos", ScaleMethod::Lanczos),
    ];
    for case in &SCALE_CASES {
        let mut group = c.benchmark_group(case.name);
        group.sample_size(10);
        group.throughput(Throughput::Elements((case.output.0 * case.output.1) as u64));
        for (name, method) in methods {
            group.bench_function(name, |b| {
                b.iter(|| {
                    scale(
                        black_box(&src),
                        case.format,
                        method,
                        case.input.0,
                        case.input.1,
                        case.output.0,
                        case.output.1,
                    )
                })
            });
        }
        group.finish();
    }
}

criterion_group!(benches, bench_convert, bench_scale);
criterion_main!(benches);
