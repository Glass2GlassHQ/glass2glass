// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(target_os = "windows", feature = "d3d12-decode"))]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/decode_passes.rs"]
mod decode_passes;
#[path = "common/parsed_access_units.rs"]
mod parsed_access_units;
#[path = "common/recovery_point.rs"]
mod recovery_point;
#[path = "common/timed_pictures.rs"]
mod timed_pictures;

use g2g_core::runtime::block_on;
use g2g_core::VideoCodec;
use g2g_plugins::d3d12videodec::{D3D12DecodeSupport, D3D12H264Dec};
use recovery_point::{RecoveryPointStream, INTRA_REFRESH, OPEN_GOP};

// concurrent device creation crashes some drivers
static GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn assert_pictures_recover(fixture: &RecoveryPointStream) {
    let _gpu = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if let Err(error) = &D3D12DecodeSupport::get().h264 {
        eprintln!("skipping: no D3D12 H.264 decode device ({error:?})");
        return;
    }
    let codec = VideoCodec::H264;
    let units = block_on(parsed_access_units::parsed_access_units(
        codec,
        fixture.stream,
    ));
    for jump_from in [fixture.recovery_point_unit + 2, units.len()] {
        fixture.assert_pictures_recover(&units, jump_from, |passes| {
            block_on(decode_passes::decode(D3D12H264Dec::new(), codec, passes))
        });
    }
}

#[test]
fn a_jump_back_to_a_recovery_point_mixes_no_pictures() {
    assert_pictures_recover(&OPEN_GOP);
}

#[test]
fn intra_refresh_repairs_the_pictures_after_a_jump_back() {
    assert_pictures_recover(&INTRA_REFRESH);
}
