// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use std::eprintln;

use g2g_core::runtime::Registry;

/// The plugin arguments, split out of the command line so what is left is the
/// tool's positional arguments and mode flags.
#[derive(Debug, Default)]
pub struct PluginArgs {
    /// Each `--plugin <path>`: a shared object to load.
    plugins: Vec<String>,
    /// Each `--trusted-key <path>`: an Ed25519 public key file.
    trusted_keys: Vec<String>,
}

/// Pull every `--plugin` / `--trusted-key` (either spelling) out of `raw`,
/// returning them and the remaining arguments. Messages start with `tool`.
pub fn split_plugin_args(tool: &str, raw: Vec<String>) -> (PluginArgs, Vec<String>) {
    let mut found = PluginArgs::default();
    let mut rest = Vec::new();
    let mut iter = raw.into_iter();
    while let Some(arg) = iter.next() {
        let flag = ["--plugin", "--trusted-key"]
            .into_iter()
            .find(|f| arg == *f || arg.starts_with(&format!("{f}=")));
        let Some(flag) = flag else {
            rest.push(arg);
            continue;
        };
        let value = match arg.strip_prefix(&format!("{flag}=")) {
            Some(inline) => Some(inline.to_string()),
            None => iter.next(),
        };
        match value {
            Some(path) if flag == "--plugin" => found.plugins.push(path),
            Some(path) => found.trusted_keys.push(path),
            None => eprintln!("{tool}: {flag} needs a path argument"),
        }
    }
    (found, rest)
}

#[cfg(feature = "plugin-loader")]
fn exit_with(tool: &str, err: &dyn core::fmt::Display) -> ! {
    eprintln!("{tool}: {err}");
    std::process::exit(1)
}

/// Load `$G2G_PLUGIN_PATH` + each `--plugin` path into `reg`, ending the
/// process on a failure. Compiled out without `plugin-loader`.
#[cfg(all(feature = "plugin-loader", not(feature = "plugin-signing")))]
pub fn load_plugins(tool: &str, reg: &mut Registry, args: &PluginArgs) {
    use crate::plugin_loader;
    if !args.trusted_keys.is_empty() {
        exit_with(
            tool,
            &"built without the `plugin-signing` feature; --trusted-key cannot be honoured",
        );
    }
    if let Err(err) = plugin_loader::load_from_env(reg) {
        exit_with(tool, &err);
    }
    for path in &args.plugins {
        if let Err(err) = plugin_loader::load_plugin(path, reg) {
            exit_with(tool, &err);
        }
    }
}

/// The same with signature verification: `--trusted-key` adds to whatever
/// `$G2G_PLUGIN_TRUSTED_KEYS` names, and the resulting set gates both the path
/// scan and each explicit `--plugin`.
#[cfg(feature = "plugin-signing")]
pub fn load_plugins(tool: &str, reg: &mut Registry, args: &PluginArgs) {
    use crate::plugin_loader::{self, default_policy};
    let mut trusted =
        plugin_loader::trusted_keys_from_env().unwrap_or_else(|err| exit_with(tool, &err));
    for path in &args.trusted_keys {
        if let Err(err) = trusted.trust_key_file(path) {
            exit_with(tool, &err);
        }
    }
    if let Err(err) = plugin_loader::load_from_env_verified(reg, &trusted) {
        exit_with(tool, &err);
    }
    for path in &args.plugins {
        if let Err(err) = plugin_loader::load_plugin_verified(path, reg, &trusted, &default_policy)
        {
            exit_with(tool, &err);
        }
    }
}

#[cfg(not(feature = "plugin-loader"))]
pub fn load_plugins(tool: &str, _reg: &mut Registry, args: &PluginArgs) {
    if !args.plugins.is_empty()
        || !args.trusted_keys.is_empty()
        || std::env::var_os("G2G_PLUGIN_PATH").is_some()
    {
        eprintln!(
            "{tool}: built without the `plugin-loader` feature; \
             --plugin / --trusted-key / $G2G_PLUGIN_PATH ignored"
        );
    }
}
