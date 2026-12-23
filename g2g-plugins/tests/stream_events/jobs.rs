// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use std::collections::BTreeMap;
use std::fmt::Debug;
use std::future::Future;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use g2g_core::runtime::Registry;
use g2g_plugins::registry::default_registry;

use super::verdict::Verdicts;

pub(crate) fn block_on<T>(future: impl Future<Output = T>) -> T {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        // `settle` waits for the elements that convert on tokio's blocking pool by queueing behind them
        .max_blocking_threads(1)
        .build()
        .expect("a runtime")
        .block_on(future)
}

// a panicking element is a failure of that element alone
pub(crate) fn block_on_caught<T>(
    future: impl Future<Output = Result<T, String>>,
) -> Result<T, String> {
    catch_unwind(AssertUnwindSafe(|| block_on(future))).unwrap_or_else(|panic| {
        let message = panic
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| panic.downcast_ref::<&str>().map(|text| text.to_string()));
        Err(format!("panicked: {}", message.unwrap_or_default()))
    })
}

// no element is this slow, one that runs for longer loops without end
const STUCK: Duration = Duration::from_secs(180);

pub(crate) fn on_every_core<S: Copy + Ord + Debug + Send, Job: Debug + Sync>(
    jobs: &[Job],
    check: impl Fn(&Registry, &Job) -> Verdicts<S> + Sync,
) -> Verdicts<S> {
    let next = AtomicUsize::new(0);
    let running = Mutex::new(BTreeMap::new());
    let workers = std::thread::available_parallelism().map_or(1, usize::from);
    std::thread::scope(|scope| {
        let work = || {
            let registry = default_registry();
            let mut verdicts = Verdicts::default();
            loop {
                let index = next.fetch_add(1, Ordering::Relaxed);
                let Some(job) = jobs.get(index) else {
                    return verdicts;
                };
                running.lock().expect("jobs").insert(index, Instant::now());
                verdicts.merge(check(&registry, job));
                running.lock().expect("jobs").remove(&index);
            }
        };
        let handles: Vec<_> = (0..workers).map(|_| scope.spawn(work)).collect();
        while !handles.iter().all(|handle| handle.is_finished()) {
            std::thread::sleep(Duration::from_millis(20));
            for (index, started) in running.lock().expect("jobs").iter() {
                if started.elapsed() > STUCK {
                    eprintln!("{:?} runs without end", jobs[*index]);
                    // a panic waits for the thread that never ends
                    std::process::exit(1);
                }
            }
        }
        let mut all = Verdicts::default();
        for handle in handles {
            all.merge(handle.join().expect("a worker"));
        }
        all
    })
}
