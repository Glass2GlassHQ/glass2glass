// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use g2g_core::Colorimetry;

use crate::colorspace::{transfer_curve, DEFAULT_HDR_PEAK_NITS};

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct HdrSource {
    pub(crate) colorimetry: Colorimetry,
    pub(crate) peak_nits: f64,
}

impl HdrSource {
    // `None` for video whose transfer is not PQ or HLG
    pub(crate) fn of(colorimetry: Colorimetry, stream_peak_nits: Option<f32>) -> Option<Self> {
        let pq_peak_nits = stream_peak_nits.map_or(DEFAULT_HDR_PEAK_NITS.into(), f64::from);
        let peak_nits = transfer_curve(colorimetry.transfer)?.peak_nits(pq_peak_nits)?;
        Some(Self {
            colorimetry,
            peak_nits,
        })
    }

    #[cfg(feature = "software-render")]
    pub(crate) fn light_transform(
        &self,
    ) -> Result<alloc::boxed::Box<crate::colorspace::LightTransform>, g2g_core::G2gError> {
        // the renderers draw BT.709 codes unchanged, so BT.709 is what their targets show
        crate::colorspace::LightTransform::build(
            self.colorimetry,
            Colorimetry::BT709,
            self.peak_nits,
        )
        .map(|light| light.expect("PQ and HLG differ from the BT.709 transfer"))
    }
}
