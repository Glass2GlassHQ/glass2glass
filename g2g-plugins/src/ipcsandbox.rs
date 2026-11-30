// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use std::io;
use std::os::fd::{AsRawFd, OwnedFd};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command};

use landlock::{
    Access, AccessFs, CompatLevel, Compatible, PathBeneath, PathFd, Ruleset, RulesetAttr,
    RulesetCreated, RulesetCreatedAttr, RulesetError, ABI,
};
use seccompiler::{
    BpfProgram, SeccompAction, SeccompCmpArgLen, SeccompCmpOp, SeccompCondition, SeccompFilter,
    SeccompRule,
};

#[derive(Debug, Default, Clone)]
pub struct FollowerSandbox {
    pub readable: Vec<PathBuf>,
    pub writable: Vec<PathBuf>,
    pub isolate_network: bool,
}

// landlock ABI 3 (Linux 6.2) is the first that also stops truncating a read-only file
const LANDLOCK_ABI: ABI = ABI::V3;
// ld.so reads these before the follower's main runs
const SYSTEM_READABLE: &[&str] = &["/usr", "/lib", "/lib64", "/etc/ld.so.cache"];

fn rule(path: &Path, access: landlock::BitFlags<AccessFs>) -> io::Result<PathBeneath<PathFd>> {
    let access = match path.is_dir() {
        true => access,
        false => access & AccessFs::from_file(LANDLOCK_ABI),
    };
    let fd = PathFd::new(path).map_err(|error| {
        io::Error::new(
            io::ErrorKind::NotFound,
            alloc::format!("{}: {error}", path.display()),
        )
    })?;
    Ok(PathBeneath::new(fd, access))
}

fn filesystem_rules(launcher: &Path, sandbox: &FollowerSandbox) -> io::Result<RulesetCreated> {
    let read = AccessFs::from_read(LANDLOCK_ABI);
    let system = SYSTEM_READABLE
        .iter()
        .map(Path::new)
        .filter(|path| path.exists());
    let readable = system
        .chain([launcher])
        .chain(sandbox.readable.iter().map(PathBuf::as_path))
        .map(|path| rule(path, read));
    let writable = sandbox
        .writable
        .iter()
        .map(|path| rule(path, AccessFs::from_all(LANDLOCK_ABI)));
    let rules = readable.chain(writable).collect::<io::Result<Vec<_>>>()?;
    Ruleset::default()
        .set_compatibility(CompatLevel::HardRequirement)
        .handle_access(AccessFs::from_all(LANDLOCK_ABI))
        .map_err(io::Error::other)?
        .create()
        .map_err(io::Error::other)?
        .add_rules(rules.into_iter().map(Ok::<_, RulesetError>))
        .map_err(io::Error::other)
}

// demuxers and decoders never make these calls, each gets EPERM
const DENIED_SYSCALLS: &[libc::c_long] = &[
    libc::SYS_ptrace,
    libc::SYS_process_vm_readv,
    libc::SYS_process_vm_writev,
    libc::SYS_mount,
    libc::SYS_umount2,
    libc::SYS_pivot_root,
    libc::SYS_chroot,
    libc::SYS_fsopen,
    libc::SYS_fsmount,
    libc::SYS_fsconfig,
    libc::SYS_move_mount,
    libc::SYS_open_tree,
    libc::SYS_mount_setattr,
    libc::SYS_swapon,
    libc::SYS_swapoff,
    libc::SYS_reboot,
    libc::SYS_kexec_load,
    libc::SYS_kexec_file_load,
    libc::SYS_init_module,
    libc::SYS_finit_module,
    libc::SYS_delete_module,
    libc::SYS_bpf,
    libc::SYS_perf_event_open,
    libc::SYS_keyctl,
    libc::SYS_add_key,
    libc::SYS_request_key,
    libc::SYS_userfaultfd,
    libc::SYS_unshare,
    libc::SYS_setns,
    libc::SYS_acct,
    libc::SYS_quotactl,
    libc::SYS_open_by_handle_at,
    libc::SYS_name_to_handle_at,
    libc::SYS_fanotify_init,
    libc::SYS_settimeofday,
    libc::SYS_clock_settime,
    libc::SYS_clock_adjtime,
    libc::SYS_adjtimex,
    libc::SYS_syslog,
    libc::SYS_vhangup,
    #[cfg(target_arch = "x86_64")]
    libc::SYS_iopl,
    #[cfg(target_arch = "x86_64")]
    libc::SYS_ioperm,
];

// AF_UNIX stays allowed for the ipc link
const DENIED_SOCKET_FAMILIES: &[libc::c_int] = &[libc::AF_INET, libc::AF_INET6, libc::AF_PACKET];

fn syscall_filter() -> io::Result<BpfProgram> {
    let mut rules: BTreeMap<i64, Vec<SeccompRule>> = DENIED_SYSCALLS
        .iter()
        .map(|&syscall| (syscall, Vec::new()))
        .collect();
    let socket_rules = DENIED_SOCKET_FAMILIES
        .iter()
        .map(|&family| {
            let domain =
                SeccompCondition::new(0, SeccompCmpArgLen::Dword, SeccompCmpOp::Eq, family as u64)?;
            SeccompRule::new(Vec::from([domain]))
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(io::Error::other)?;
    rules.insert(libc::SYS_socket, socket_rules);
    let arch = std::env::consts::ARCH
        .try_into()
        .map_err(io::Error::other)?;
    let filter = SeccompFilter::new(
        rules,
        SeccompAction::Allow,
        SeccompAction::Errno(libc::EPERM as u32),
        arch,
    )
    .map_err(io::Error::other)?;
    filter.try_into().map_err(io::Error::other)
}

fn os_result(result: libc::c_int) -> io::Result<()> {
    match result {
        -1 => Err(io::Error::last_os_error()),
        _ => Ok(()),
    }
}

pub fn spawn_sandboxed_follower(
    command: &mut Command,
    socket: OwnedFd,
    sandbox: &FollowerSandbox,
) -> io::Result<Child> {
    let launcher = PathBuf::from(command.get_program());
    if !launcher.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "the follower program must be a path to a file, landlock has no rule for a PATH lookup",
        ));
    }
    let mut filesystem = Some(filesystem_rules(&launcher, sandbox)?);
    let syscalls = syscall_filter()?;
    let socket_fd = socket.as_raw_fd();
    let isolate_network = sandbox.isolate_network;
    // SAFETY: the closure runs in the forked child before exec, and outside its error paths it only makes system calls
    unsafe {
        command.pre_exec(move || {
            // the follower reads the socket by number, so it has to survive exec
            os_result(libc::fcntl(socket_fd, libc::F_SETFD, 0))?;
            if isolate_network {
                // an unprivileged process may create a network namespace only inside a new user namespace
                os_result(libc::unshare(
                    libc::CLONE_NEWUSER | libc::CLONE_NEWNET | libc::CLONE_NEWIPC,
                ))?;
            }
            // a second spawn of the same command finds the ruleset already used
            let filesystem = filesystem.take().ok_or(io::ErrorKind::InvalidInput)?;
            filesystem.restrict_self().map_err(io::Error::other)?;
            seccompiler::apply_filter(&syscalls).map_err(io::Error::other)
        });
    }
    let child = command.spawn();
    drop(socket);
    child
}
