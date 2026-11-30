// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64"),
    feature = "ipcpipeline"
))]

use std::net::TcpListener;
use std::os::fd::{AsRawFd, IntoRawFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::Duration;

use g2g_core::runtime::{run_graph, GraphNode, RunStats};
use g2g_core::{G2gError, Graph, PipelineClock};
use g2g_plugins::fakesink::FakeSink;
use g2g_plugins::ipcpipelinesrc::IpcPipelineSrc;
use g2g_plugins::ipcsandbox::{spawn_sandboxed_follower, FollowerSandbox};

const LINK_CAPACITY: usize = 4;
const CAT: &str = "/usr/bin/cat";
const TOUCH: &str = "/usr/bin/touch";
const BASH: &str = "/usr/bin/bash";
const READLINK: &str = "/usr/bin/readlink";
const NETWORK_NAMESPACE: &str = "/proc/self/ns/net";

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(tag: &str) -> Self {
        let path = std::env::temp_dir().join(format!("g2g-m2675-{}-{tag}", std::process::id()));
        std::fs::create_dir_all(&path).expect("create the scratch dir");
        Self(path)
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn unused_socket() -> OwnedFd {
    let (ours, theirs) = UnixStream::pair().expect("socketpair");
    drop(ours);
    theirs.into()
}

fn sandboxed(command: &mut Command, sandbox: &FollowerSandbox) -> Output {
    command.stdout(Stdio::piped()).stderr(Stdio::null());
    spawn_sandboxed_follower(command, unused_socket(), sandbox)
        .expect("spawn the sandboxed command")
        .wait_with_output()
        .expect("wait for the sandboxed command")
}

fn reading(path: &Path) -> Command {
    let mut command = Command::new(CAT);
    command.arg(path);
    command
}

#[test]
fn a_sandboxed_follower_reads_only_the_paths_it_was_given() {
    let scratch = ScratchDir::new("read");
    let secret = scratch.0.join("secret");
    std::fs::write(&secret, "visible").unwrap();
    let allowed = FollowerSandbox {
        readable: Vec::from([secret.clone()]),
        ..FollowerSandbox::default()
    };

    let denied = sandboxed(&mut reading(&secret), &FollowerSandbox::default());
    let granted = sandboxed(&mut reading(&secret), &allowed);

    assert!(!denied.status.success(), "{denied:?}");
    assert!(granted.status.success(), "{granted:?}");
    assert_eq!(granted.stdout, b"visible");
}

#[test]
fn a_sandboxed_follower_writes_only_where_it_was_allowed() {
    let scratch = ScratchDir::new("write");
    let created = scratch.0.join("created");
    let allowed = FollowerSandbox {
        writable: Vec::from([scratch.0.clone()]),
        ..FollowerSandbox::default()
    };

    let denied = sandboxed(
        Command::new(TOUCH).arg(&created),
        &FollowerSandbox::default(),
    );
    let denied_created = created.exists();
    let granted = sandboxed(Command::new(TOUCH).arg(&created), &allowed);

    assert!(!denied.status.success(), "{denied:?}");
    assert!(!denied_created);
    assert!(granted.status.success(), "{granted:?}");
    assert!(created.exists());
}

#[test]
fn a_sandboxed_follower_opens_no_network_socket() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().unwrap().port();
    let connect = format!("exec 3<>/dev/tcp/127.0.0.1/{port}");

    let unconfined = Command::new(BASH)
        .args(["-c", &connect])
        .status()
        .expect("run bash");
    let confined_without_connecting = sandboxed(
        Command::new(BASH).args(["-c", "true"]),
        &FollowerSandbox::default(),
    );
    let confined = sandboxed(
        Command::new(BASH).args(["-c", &connect]),
        &FollowerSandbox::default(),
    );

    assert!(unconfined.success());
    assert!(confined_without_connecting.status.success());
    assert!(!confined.status.success(), "{confined:?}");
}

#[test]
fn an_isolated_follower_runs_in_its_own_network_namespace() {
    let ours = std::fs::read_link(NETWORK_NAMESPACE).expect("read our network namespace");
    let namespace_of = |isolate_network| {
        let sandbox = FollowerSandbox {
            isolate_network,
            ..FollowerSandbox::default()
        };
        let output = sandboxed(Command::new(READLINK).arg(NETWORK_NAMESPACE), &sandbox);
        assert!(output.status.success(), "{output:?}");
        PathBuf::from(String::from_utf8(output.stdout).unwrap().trim())
    };

    assert_eq!(namespace_of(false), ours);
    assert_ne!(namespace_of(true), ours);
}

#[test]
fn a_follower_named_without_a_path_is_refused() {
    let error = spawn_sandboxed_follower(
        &mut Command::new("cat"),
        unused_socket(),
        &FollowerSandbox::default(),
    )
    .expect_err("a PATH lookup has no landlock rule");

    assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput);
}

// ffmpeg -f lavfi -i testsrc=size=64x48:rate=25:duration=3 -c:v libx264 -g 10 -keyint_min 10 -sc_threshold 0 -bf 0
const MP4_FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/h264_64x48_25fps_gop10.mp4"
);
const FIXTURE_FRAMES: u64 = 75;

async fn demux_in_a_follower(sandbox: &FollowerSandbox) -> (Result<RunStats, G2gError>, bool) {
    let (parent_end, child_end) = UnixStream::pair().expect("socketpair");
    let child_fd = child_end.as_raw_fd();
    let mut command = Command::new(env!("CARGO_BIN_EXE_g2g-launch"));
    command.arg("-q").arg("--ipc-follower").arg(format!(
        "filesrc location={MP4_FIXTURE} ! qtdemux ! ipcpipelinesink fdin={child_fd} fdout={child_fd}"
    ));
    command.stderr(Stdio::null());
    let mut child =
        spawn_sandboxed_follower(&mut command, child_end.into(), sandbox).expect("spawn");
    let mut parent = Graph::new();
    let fd = parent_end.into_raw_fd();
    let source = parent.add_source(GraphNode::source(IpcPipelineSrc::new(fd, fd)));
    let sink = parent.add_sink(GraphNode::element(FakeSink::new()));
    parent.link(source, sink).unwrap();

    let received = tokio::time::timeout(
        Duration::from_secs(20),
        run_graph(parent, &ZeroClock, LINK_CAPACITY),
    )
    .await
    .expect("the parent run ends");
    let status = tokio::task::spawn_blocking(move || child.wait())
        .await
        .unwrap()
        .expect("child exit status");
    (received, status.success())
}

#[tokio::test]
async fn an_isolated_follower_demuxes_the_file_it_was_given() {
    let granted = FollowerSandbox {
        readable: Vec::from([PathBuf::from(MP4_FIXTURE)]),
        isolate_network: true,
        ..FollowerSandbox::default()
    };

    let (received, child_succeeded) = demux_in_a_follower(&granted).await;
    let (refused, refused_child_succeeded) = demux_in_a_follower(&FollowerSandbox::default()).await;

    assert!(child_succeeded);
    assert_eq!(
        received.expect("parent run").frames_consumed,
        FIXTURE_FRAMES
    );
    assert!(!refused_child_succeeded);
    refused.expect_err("the follower cannot open a file it was not given");
}
