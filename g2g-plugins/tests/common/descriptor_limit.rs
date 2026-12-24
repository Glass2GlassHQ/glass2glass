// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// lowers how many descriptors the process can open, and restores the limit on drop
pub(crate) struct DescriptorLimit(libc::rlimit);

fn set_limit(limit: &libc::rlimit) {
    // SAFETY: `limit` is a valid rlimit for the whole call
    let result = unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, limit) };
    assert_eq!(result, 0, "{}", std::io::Error::last_os_error());
}

impl DescriptorLimit {
    pub(crate) fn above_open(free: u64) -> Self {
        let highest_open = std::fs::read_dir("/proc/self/fd")
            .unwrap()
            .filter_map(|entry| entry.ok()?.file_name().to_str()?.parse::<u64>().ok())
            .max()
            .unwrap();
        let mut original = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: `original` is a valid rlimit to write into
        let result = unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut original) };
        assert_eq!(result, 0, "{}", std::io::Error::last_os_error());
        set_limit(&libc::rlimit {
            rlim_cur: (highest_open + free) as libc::rlim_t,
            ..original
        });
        Self(original)
    }
}

impl Drop for DescriptorLimit {
    fn drop(&mut self) {
        set_limit(&self.0);
    }
}
