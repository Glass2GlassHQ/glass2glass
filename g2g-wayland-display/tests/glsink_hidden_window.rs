// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(target_os = "linux", feature = "gl-sink"))]

use std::sync::mpsc;
use std::time::Duration;

use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::PipelineClock;
use g2g_plugins::registry::default_registry;
use g2g_wayland_display::waylanddisplaysrc::{
    WaylandDisplay, WaylandDisplaySettings, SOFTWARE_RENDERING,
};

const WIDTH: u32 = 160;
const HEIGHT: u32 = 128;
const FRAMERATE: u32 = 30;
const FRAMES: u64 = 10;
const TIMEOUT: Duration = Duration::from_secs(20);

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

fn current_thread_runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("builds a runtime")
}

#[test]
fn glsink_plays_to_the_end_in_a_window_the_compositor_never_asks_to_redraw() {
    // the desktop sends frame callbacks only while its picture is captured, and nothing captures it here
    let desktop = current_thread_runtime()
        .block_on(WaylandDisplay::start(WaylandDisplaySettings {
            width: WIDTH,
            height: HEIGHT,
            framerate_q16: FRAMERATE << 16,
            render_node: String::from(SOFTWARE_RENDERING),
            xwayland: false,
        }))
        .expect("the desktop starts");
    // the window connects to the compositor WAYLAND_DISPLAY names
    std::env::set_var("WAYLAND_DISPLAY", &desktop.names().wayland_socket);

    let (finished, outcome) = mpsc::channel();
    std::thread::spawn(move || {
        let line = format!(
            "videotestsrc num-buffers={FRAMES} ! video/x-raw,format=NV12,width={WIDTH},height={HEIGHT},framerate={FRAMERATE}/1 ! glsink"
        );
        let graph = parse_launch(&default_registry(), &line).expect("parses the line");
        let stats = current_thread_runtime().block_on(run_graph(graph, &ZeroClock, 2));
        finished.send(stats.map(|stats| stats.frames_consumed))
    });
    let frames = outcome
        .recv_timeout(TIMEOUT)
        .expect("the stream ends and the window closes")
        .expect("the stream runs");
    assert_eq!(frames, FRAMES);
}
