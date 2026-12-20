// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use ash::vk;

/// Mastering-display metadata for the HDR10 (`VkHdrMetadataEXT`) present.
/// Defaults to BT.2020 (Rec.2100) primaries + D65 white and a 1000-nit peak, the
/// typical HDR10 grade, for a stream that carries none. When the frames arrive
/// with an [`HdrStaticMeta`](g2g_core::meta::HdrStaticMeta) (the H.264 / H.265
/// parser mines it from the mastering-display / content-light-level SEI),
/// `WgpuSink` folds it in with [`with_stream_meta`](Self::with_stream_meta) so the
/// display gets the grade the content was actually mastered on. Chromaticities
/// are CIE xy; luminances are nits (cd/m^2).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct HdrMasteringDisplay {
    /// Display primaries as `(x, y)` in R, G, B order.
    pub(crate) display_primaries: [(f32, f32); 3],
    pub(crate) white_point: (f32, f32),
    pub(crate) max_luminance: f32,
    pub(crate) min_luminance: f32,
    pub(crate) max_content_light_level: f32,
    pub(crate) max_frame_average_light_level: f32,
}

impl Default for HdrMasteringDisplay {
    fn default() -> Self {
        Self {
            display_primaries: [(0.708, 0.292), (0.170, 0.797), (0.131, 0.046)],
            white_point: (0.3127, 0.3290),
            max_luminance: 1000.0,
            min_luminance: 0.005,
            max_content_light_level: 1000.0,
            max_frame_average_light_level: 400.0,
        }
    }
}

impl HdrMasteringDisplay {
    /// Fold a stream's HDR10 static metadata in: each half the stream carried
    /// (the ST 2086 mastering display, the CTA-861.3 light levels) replaces these
    /// values, and a half it omitted keeps the default.
    #[cfg(feature = "metadata")]
    pub(crate) fn with_stream_meta(mut self, meta: &g2g_core::meta::HdrStaticMeta) -> Self {
        if let Some(m) = meta.mastering {
            self.display_primaries = m.display_primaries.map(|c| (c.x, c.y));
            self.white_point = (m.white_point.x, m.white_point.y);
            self.max_luminance = m.max_luminance;
            self.min_luminance = m.min_luminance;
        }
        if let Some(cll) = meta.max_content_light_level {
            self.max_content_light_level = cll as f32;
        }
        if let Some(fall) = meta.max_frame_average_light_level {
            self.max_frame_average_light_level = fall as f32;
        }
        self
    }
}

/// A CIE xy chromaticity as the `VkXYColorEXT` the metadata wants.
fn xy(x: f32, y: f32) -> vk::XYColorEXT {
    vk::XYColorEXT { x, y }
}

/// Build `VkHdrMetadataEXT` from a mastering display. Pure.
fn hdr10_metadata(m: HdrMasteringDisplay) -> vk::HdrMetadataEXT<'static> {
    let [r, g, b] = m.display_primaries;
    vk::HdrMetadataEXT::default()
        .display_primary_red(xy(r.0, r.1))
        .display_primary_green(xy(g.0, g.1))
        .display_primary_blue(xy(b.0, b.1))
        .white_point(xy(m.white_point.0, m.white_point.1))
        .max_luminance(m.max_luminance)
        .min_luminance(m.min_luminance)
        .max_content_light_level(m.max_content_light_level)
        .max_frame_average_light_level(m.max_frame_average_light_level)
}

// wgpu sets a surface's colour space but writes no HDR metadata, so the call goes to the swapchain wgpu built
pub(crate) fn set_surface_hdr_metadata(
    device: &wgpu::Device,
    surface: &wgpu::Surface<'_>,
    mastering: HdrMasteringDisplay,
) {
    // SAFETY: the hal guards only lend the live device and surface handles for this call
    unsafe {
        let Some(hal_device) = device.as_hal::<wgpu_hal::api::Vulkan>() else {
            return;
        };
        if !hal_device
            .enabled_device_extensions()
            .contains(&ash::ext::hdr_metadata::NAME)
        {
            return;
        }
        let Some(hal_surface) = surface.as_hal::<wgpu_hal::api::Vulkan>() else {
            return;
        };
        let Some(swapchain) = hal_surface.raw_native_swapchain() else {
            return;
        };
        let functions = ash::ext::hdr_metadata::Device::new(
            hal_device.shared_instance().raw_instance(),
            hal_device.raw_device(),
        );
        functions.set_hdr_metadata(&[swapchain], &[hdr10_metadata(mastering)]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hdr10_metadata_uses_bt2020_primaries() {
        let md = hdr10_metadata(HdrMasteringDisplay {
            max_luminance: 1200.0,
            ..Default::default()
        });
        // BT.2020 red primary + D65 white + the peak we passed.
        assert!((md.display_primary_red.x - 0.708).abs() < 1e-6);
        assert!((md.display_primary_green.y - 0.797).abs() < 1e-6);
        assert!((md.white_point.x - 0.3127).abs() < 1e-6);
        assert!((md.max_luminance - 1200.0).abs() < 1e-3);
    }

    #[test]
    #[cfg(feature = "metadata")]
    fn stream_metadata_replaces_the_default_grade() {
        use g2g_core::meta::{Chromaticity, HdrStaticMeta, MasteringDisplay};
        let xy = |x, y| Chromaticity { x, y };
        // A DCI-P3 grade at 4000 nits: every field must reach VkHdrMetadataEXT.
        let meta = HdrStaticMeta {
            mastering: Some(MasteringDisplay {
                display_primaries: [xy(0.680, 0.320), xy(0.265, 0.690), xy(0.150, 0.060)],
                white_point: xy(0.3127, 0.3290),
                max_luminance: 4000.0,
                min_luminance: 0.0001,
            }),
            max_content_light_level: Some(3800),
            max_frame_average_light_level: Some(600),
        };
        let md = hdr10_metadata(HdrMasteringDisplay::default().with_stream_meta(&meta));
        assert!((md.display_primary_red.x - 0.680).abs() < 1e-6, "P3 red");
        assert!(
            (md.display_primary_green.y - 0.690).abs() < 1e-6,
            "P3 green"
        );
        assert!((md.display_primary_blue.x - 0.150).abs() < 1e-6, "P3 blue");
        assert!((md.max_luminance - 4000.0).abs() < 1e-3);
        assert!((md.max_content_light_level - 3800.0).abs() < 1e-3);
        assert!((md.max_frame_average_light_level - 600.0).abs() < 1e-3);
    }

    #[test]
    #[cfg(feature = "metadata")]
    fn light_levels_alone_keep_the_default_primaries() {
        use g2g_core::meta::HdrStaticMeta;
        let meta = HdrStaticMeta {
            mastering: None,
            max_content_light_level: Some(500),
            max_frame_average_light_level: None,
        };
        let m = HdrMasteringDisplay::default().with_stream_meta(&meta);
        assert_eq!(
            m.display_primaries,
            HdrMasteringDisplay::default().display_primaries
        );
        assert!((m.max_content_light_level - 500.0).abs() < 1e-3);
        assert!(
            (m.max_frame_average_light_level - 400.0).abs() < 1e-3,
            "the omitted half keeps the default"
        );
    }
}
