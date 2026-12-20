#!/usr/bin/env bash
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

set -euo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$HERE/g2g-ml/tests/fixtures/ocr"
FONT="${G2G_OCR_FONT:-/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf}"

fetch() {
  local url="$1" file="$2" sha="$3"
  if ! echo "$sha  $OUT/$file" | sha256sum --check --status 2>/dev/null; then
    curl -fsSL -o "$OUT/$file" "$url"
    echo "$sha  $OUT/$file" | sha256sum --check
  fi
}

fetch https://huggingface.co/ml6team/craft-onnx/resolve/0f8a2bae7dcd3f5166323b9d9000d7a0bd075fea/craft.onnx \
  craft.onnx 57bd181360c9fb156ae6ca34160c3bd11fe437c3d140642174024c6604b86a0b
PADDLE=https://huggingface.co/monkt/paddleocr-onnx/resolve/7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65/languages/english
fetch "$PADDLE/rec.onnx" rec.onnx 4e16deb22c4da6468bdca539b2cd3c8687825538b67109177c47d359ab994cd7
fetch "$PADDLE/dict.txt" dict.txt e025a66d31f327ba0c232e03f407ae8d105e1e709e7ccb3f408aa778c24e70d6

uv run -q --with pillow python -I "$OUT/gen.py" "$FONT"
