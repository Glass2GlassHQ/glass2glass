// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileGrid {
    pub rows: u16,
    pub columns: u16,
    pub tile_width: u32,
    pub tile_height: u32,
    pub output_width: u32,
    pub output_height: u32,
}

impl TileGrid {
    pub fn tile_count(&self) -> u32 {
        u32::from(self.rows) * u32::from(self.columns)
    }

    // ISO/IEC 23008-12 6.6.2.3: the output crops into the last column and row only
    pub fn covers_output(&self) -> bool {
        let spans = |count: u16, tile: u32, output: u32| {
            let count = u32::from(count);
            count > 0
                && output > 0
                && count.checked_mul(tile).is_some_and(|span| span >= output)
                && (count - 1)
                    .checked_mul(tile)
                    .is_some_and(|before_last| before_last < output)
        };
        spans(self.columns, self.tile_width, self.output_width)
            && spans(self.rows, self.tile_height, self.output_height)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GridTile {
    // raster order: left to right, then top to bottom
    pub index: u32,
    pub grid: TileGrid,
}

#[cfg(feature = "metadata")]
mod assembler {
    use alloc::boxed::Box;

    use g2g_core::meta::{FrameMeta, Propagation, Transform};

    use super::GridTile;

    impl FrameMeta for GridTile {
        fn as_any(&self) -> &dyn core::any::Any {
            self
        }

        fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
            self
        }

        fn clone_box(&self) -> Box<dyn FrameMeta> {
            Box::new(*self)
        }

        fn propagate(&self, transform: Transform) -> Propagation {
            match transform {
                Transform::Copy => Propagation::Keep,
                _ => Propagation::Drop,
            }
        }
    }
}
