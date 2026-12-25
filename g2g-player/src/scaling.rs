// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use std::sync::Mutex;

use crate::{PlayerCore, PropertyChange, ScaleMethod};

#[derive(Debug)]
pub(crate) struct PictureScaling(Mutex<ScaleMethod>);

// mpv's scale
const DEFAULT_SCALE_METHOD: ScaleMethod = ScaleMethod::Lanczos;

impl Default for PictureScaling {
    fn default() -> Self {
        Self(Mutex::new(DEFAULT_SCALE_METHOD))
    }
}

impl PictureScaling {
    pub(crate) fn method(&self) -> ScaleMethod {
        *self.0.lock().expect("scale method lock")
    }
}

impl PlayerCore {
    /// Pick the filter a picture is resized to the target with. It takes effect at
    /// once, on a paused picture too, and stays set for later loads.
    pub fn set_scale_method(&self, method: ScaleMethod) {
        *self.shared.scaling.0.lock().expect("scale method lock") = method;
        self.shared.report(PropertyChange::ScaleMethod(method));
        self.shared.frames.request_redraw();
    }
}
