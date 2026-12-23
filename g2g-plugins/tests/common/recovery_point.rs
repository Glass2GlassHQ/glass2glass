// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use g2g_core::frame::Frame;

use crate::timed_pictures::{times, Picture};

pub(crate) struct RecoveryPointStream {
    pub(crate) stream: &'static [u8],
    pub(crate) recovery_point_unit: usize,
    // the first unit whose picture references nothing from before the recovery point
    recovered_unit: usize,
}

// an I picture with a recovery point SEI, then a B picture that also references the GOP before it
pub(crate) const OPEN_GOP: RecoveryPointStream = RecoveryPointStream {
    stream: include_bytes!("../fixtures/h264_320x240_opengop.h264"),
    recovery_point_unit: 9,
    recovered_unit: 11,
};

// tools/h264-intra-refresh-fixture.sh
pub(crate) const INTRA_REFRESH: RecoveryPointStream = RecoveryPointStream {
    stream: include_bytes!("../fixtures/h264_320x240_intra_refresh.h264"),
    recovery_point_unit: 15,
    recovered_unit: 30,
};

impl RecoveryPointStream {
    pub(crate) fn assert_pictures_recover(
        &self,
        units: &[Frame],
        jump_from: usize,
        decode: impl Fn(&[&[Frame]]) -> Vec<Picture>,
    ) {
        let replayed = &units[self.recovery_point_unit..];
        let recovered_pts = units[self.recovered_unit].timing.pts_ns;
        let whole = decode(&[units]);
        let replay = decode(&[replayed]);
        let before_jump = &units[..jump_from];
        let first_pass = decode(&[before_jump]);
        let pictures = decode(&[before_jump, replayed]);
        assert_eq!(
            times(&pictures),
            [times(&first_pass), times(&replay)].concat(),
            "jump from unit {jump_from}"
        );
        let (before, after) = pictures.split_at(first_pass.len());
        assert!(
            before == first_pass,
            "jump from unit {jump_from}: pictures before the jump"
        );
        for picture in after.iter().filter(|after| after.pts_ns >= recovered_pts) {
            assert!(
                whole.contains(picture),
                "jump from unit {jump_from}: the picture at {} ns differs",
                picture.pts_ns
            );
        }
    }
}
