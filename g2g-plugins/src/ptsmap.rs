// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::collections::{BTreeMap, VecDeque};

// a unit the codec drops never has its value taken
const MAX_PENDING_BY_PTS: usize = 1024;

// keyed by pts, the one value a codec carries from its input to what it emits
#[derive(Debug)]
pub(crate) struct PendingByPts<T> {
    // units sharing a pts, such as the tiles of a grid image, come out in the order they went in
    values: BTreeMap<u64, VecDeque<T>>,
    count: usize,
}

impl<T> Default for PendingByPts<T> {
    fn default() -> Self {
        Self {
            values: BTreeMap::new(),
            count: 0,
        }
    }
}

impl<T> PendingByPts<T> {
    pub(crate) fn insert(&mut self, pts_ns: u64, value: T) {
        self.values.entry(pts_ns).or_default().push_back(value);
        self.count += 1;
        while self.count > MAX_PENDING_BY_PTS {
            let mut oldest = self.values.first_entry().expect("count is above zero");
            oldest.get_mut().pop_front();
            if oldest.get().is_empty() {
                oldest.remove();
            }
            self.count -= 1;
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.count == 0
    }

    pub(crate) fn take(&mut self, pts_ns: u64) -> Option<T> {
        if self.is_empty() {
            return None;
        }
        let queue = self.values.get_mut(&pts_ns)?;
        let value = queue.pop_front()?;
        if queue.is_empty() {
            self.values.remove(&pts_ns);
        }
        self.count -= 1;
        Some(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_at_one_pts_come_out_in_insertion_order() {
        let mut pending = PendingByPts::default();
        pending.insert(0, 'a');
        pending.insert(0, 'b');
        pending.insert(40, 'c');
        assert_eq!(pending.take(0), Some('a'));
        assert_eq!(pending.take(40), Some('c'));
        assert_eq!(pending.take(0), Some('b'));
        assert_eq!(pending.take(0), None);
    }
}
