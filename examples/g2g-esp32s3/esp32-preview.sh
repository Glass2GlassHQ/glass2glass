#!/usr/bin/env bash
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
# SPDX-License-Identifier: MPL-2.0

set -euo pipefail

usage() {
    printf 'Usage: %s [serial-device]\n       %s --wifi [udp-port]\n' "$0" "$0"
}

mode=usb
if [[ ${1:-} == --wifi ]]; then
    mode=wifi
    shift
fi
if [[ ${1:-} == -h || ${1:-} == --help ]]; then
    usage
    exit 0
fi
if (( $# > 1 )); then
    usage >&2
    exit 2
fi

if [[ $mode == wifi ]]; then
    source_args=("port=${1:-5004}")
else
    device=${1:-/dev/ttyACM0}
    if [[ ! -e $device ]]; then
        echo "No board on $device. Plug the ESP32-S3 in with a data USB cable, or pass its serial device." >&2
        exit 1
    fi
    source_args=("serial-device=$device")
fi

# cargo reads .cargo/config.toml and rust-toolchain.toml from the working directory
cd -- "$(dirname -- "$0")/../.."
cargo build -p g2g-plugins --bin g2g-launch --features std,wayland-sink,st2110,analytics

if [[ $mode == usb ]]; then
    timeout 10s espflash reset --skip-update-check --non-interactive --before usb-reset \
        --chip esp32s3 --port "$device"
fi

exec "${CARGO_TARGET_DIR:-target}/debug/g2g-launch" \
    st2110videosrc "${source_args[@]}" format=gray8 width=96 height=96 \
    classification-extension-id=1 detection-extension-id=2 \
    '!' videoconvert '!' videoscale \
    '!' video/x-raw,format=RGBA,width=480,height=480 \
    '!' analyticsoverlay show-label=true show-score=true \
    '!' fpsdisplaysink video-sink=autovideosink sync=false
