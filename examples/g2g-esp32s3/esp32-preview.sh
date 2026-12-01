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

find_board() {
    if [[ -z $device_argument ]]; then
        # udev keeps this link on the board whichever ttyACM number it gets
        local espressif_by_id=(/dev/serial/by-id/usb-Espressif_USB_JTAG_serial_debug_unit_*-if00)
        device=${espressif_by_id[0]}
    fi
}

wait_for_board() {
    find_board
    if [[ ! -e $device ]]; then
        echo "Waiting for the board..." >&2
        for _ in {1..20}; do
            find_board
            [[ -e $device ]] && break
            sleep 0.5
        done
    fi
    if [[ ! -e $device ]]; then
        echo "No ESP32-S3 found. Plug it in with a data USB cable, or pass its serial device." >&2
        exit 1
    fi
    # the board sent no frames once when reset right after it was plugged in
    local settle_seconds=3
    local plugged_seconds=$(( $(date +%s) - $(stat -c %Z -- "$device") ))
    if (( plugged_seconds < settle_seconds )); then
        sleep $(( settle_seconds - plugged_seconds ))
    fi
}

if [[ $mode == wifi ]]; then
    source_args=("port=${1:-5004}")
else
    device_argument=${1:-}
    device=$device_argument
fi

# cargo reads .cargo/config.toml and rust-toolchain.toml from the working directory
cd -- "$(dirname -- "$0")/../.."
cargo build -p g2g-plugins --bin g2g-launch --features std,wayland-sink,st2110,analytics

while true; do
    if [[ $mode == usb ]]; then
        wait_for_board
        timeout 10s espflash reset --skip-update-check --non-interactive --before usb-reset \
            --chip esp32s3 --port "$device"
        source_args=("serial-device=$device")
    fi
    status=0
    "${CARGO_TARGET_DIR:-target}/debug/g2g-launch" \
        st2110videosrc "${source_args[@]}" format=gray8 width=96 height=96 \
        classification-extension-id=1 detection-extension-id=2 \
        '!' videoconvert '!' videoscale \
        '!' video/x-raw,format=RGBA,width=480,height=480 \
        '!' analyticsoverlay show-label=true show-score=true \
        '!' fpsdisplaysink video-sink=autovideosink sync=false \
        || status=$?
    # 130 and 143 are Ctrl-C and SIGTERM
    if (( status == 0 || status == 130 || status == 143 )); then
        exit "$status"
    fi
    echo "g2g-launch exited with status $status, restarting it" >&2
    sleep 1
done
