// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use windows::Win32::Media::{timeBeginPeriod, timeEndPeriod, TIMERR_NOERROR};

const PERIOD_MS: u32 = 1;

#[derive(Debug)]
pub(crate) struct MillisecondTimer(());

impl MillisecondTimer {
    pub(crate) fn start() -> Self {
        // windows wakes a tokio sleep up to 15.6 ms late at its default timer period
        // SAFETY: the call takes no pointers, and `drop` ends the period once.
        let result = unsafe { timeBeginPeriod(PERIOD_MS) };
        assert_eq!(result, TIMERR_NOERROR, "windows has a 1 ms timer period");
        Self(())
    }
}

impl Drop for MillisecondTimer {
    fn drop(&mut self) {
        // SAFETY: `start` began this period.
        unsafe { timeEndPeriod(PERIOD_MS) };
    }
}
