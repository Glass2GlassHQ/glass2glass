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

root=$(cd -- "$(dirname -- "$0")/../.." && pwd)
if [[ $mode == wifi ]]; then
    source_args=("port=${1:-5004}")
else
    device=${1:-/dev/ttyACM0}
    timeout 10s espflash reset --skip-update-check --non-interactive --before usb-reset \
        --chip esp32s3 --port "$device"
    source_args=("serial-device=$device" idle-timeout=5000000000)
fi

exec "$root/target/debug/g2g-launch" \
    st2110videosrc "${source_args[@]}" format=gray8 width=96 height=96 \
    classification-extension-id=1 detection-extension-id=2 \
    '!' videoconvert '!' videoscale \
    '!' video/x-raw,format=RGBA,width=480,height=480 \
    '!' analyticsoverlay show-label=true show-score=true \
    '!' fpsdisplaysink video-sink=autovideosink sync=false
