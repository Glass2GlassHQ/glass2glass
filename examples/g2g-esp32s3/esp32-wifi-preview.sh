#!/usr/bin/env bash
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
# SPDX-License-Identifier: MPL-2.0

set -euo pipefail

if [[ ${1:-} == -h || ${1:-} == --help ]]; then
    printf 'Usage: %s [udp-port]\n' "$0"
    exit 0
fi

demo_dir=$(cd -- "$(dirname -- "$0")" && pwd)
exec "$demo_dir/esp32-preview.sh" --wifi "$@"
