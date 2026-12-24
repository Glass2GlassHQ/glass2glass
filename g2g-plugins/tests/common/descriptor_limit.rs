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
    pub(crate) fn above_open(free: usize) -> Self {
        let listed: Vec<u64> = std::fs::read_dir("/proc/self/fd")
            .unwrap()
            .filter_map(|entry| entry.ok()?.file_name().to_str()?.parse().ok())
            .collect();
        // read_dir's descriptor is in its listing and closed by now
        // SAFETY: F_GETFD only reads the flags of a number that may be closed
        let is_open = |number: &u64| unsafe { libc::fcntl(*number as i32, libc::F_GETFD) } != -1;
        let open: Vec<u64> = listed.into_iter().filter(is_open).collect();
        // the kernel hands out the lowest unused number, so the unused ones below the highest count too
        let first_refused = (0u64..)
            .filter(|number| !open.contains(number))
            .nth(free)
            .unwrap();
        let mut original = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: `original` is a valid rlimit to write into
        let result = unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut original) };
        assert_eq!(result, 0, "{}", std::io::Error::last_os_error());
        set_limit(&libc::rlimit {
            rlim_cur: first_refused as libc::rlim_t,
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
