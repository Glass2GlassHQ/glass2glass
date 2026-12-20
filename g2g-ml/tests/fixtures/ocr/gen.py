# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

font = ImageFont.truetype(sys.argv[1], 56)
image = Image.new("RGB", (640, 360), (235, 235, 230))
draw = ImageDraw.Draw(image)
draw.rectangle((40, 40, 330, 130), fill=(20, 110, 40))
draw.text((60, 50), "EXIT 12", font=font, fill=(255, 255, 255))
draw.text((300, 220), "Platform", font=font, fill=(20, 20, 20))
word = Image.new("RGBA", (300, 80), (0, 0, 0, 0))
ImageDraw.Draw(word).text((5, 5), "Glass", font=font, fill=(150, 20, 20, 255))
word = word.rotate(20, expand=True, resample=Image.BICUBIC)
image.paste(word, (40, 170), word)
here = Path(__file__).parent
(here / "sign.rgba").write_bytes(image.convert("RGBA").tobytes())
image.save(here / "sign.png")
