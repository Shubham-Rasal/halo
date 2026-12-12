"""Render every showcase script with render.py and lay the renders out as one comparison board.

python scripts/blender_bpy/board.py scripts/blender_bpy/results/showcase/scripts.json /path/to/blender board.png"""

import json
import os
import re
import subprocess
import sys
import textwrap
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

src, blender, out = sys.argv[1], sys.argv[2], sys.argv[3]
here = os.path.dirname(os.path.abspath(__file__))
scenes = json.loads(Path(src).read_text())
work = os.path.join(os.path.dirname(os.path.abspath(out)), "renders")
os.makedirs(work, exist_ok=True)
Path(os.path.join(work, "_empty.py")).write_text("")
for n, scene in scenes.items():
    for w in ("base", "gpt", "sft"):
        Path(os.path.join(work, f"{n}_{w}.py")).write_text(scene[w])
jobs = [("_empty", "")] + [(n, w) for n in scenes for w in ("base", "gpt", "sft")]


def render(job):
    n, w = job
    name = n if not w else f"{n}_{w}"
    script = os.path.join(work, f"{name}.py")
    log = subprocess.run(
        [
            blender,
            "-b",
            "--factory-startup",
            "--python",
            os.path.join(here, "render.py"),
            "--",
            script,
            os.path.join(work, f"{name}.png"),
        ],
        capture_output=True,
        text=True,
    ).stdout
    return name, re.search(r"SCRIPT_ERROR: ?(\w*)", log).group(1), int(re.search(r"FOCUS_COUNT: (\d+)", log).group(1))


with ThreadPoolExecutor(2) as ex:
    info = {name: (err, k) for name, err, k in ex.map(render, jobs)}

S = 2
FONT = "/System/Library/Fonts/HelveticaNeue.ttc"


def font(px, weight=0):
    return ImageFont.truetype(FONT, px * S, index=weight)


CANVAS, INK, MUTE, LINE = (245, 243, 239), (28, 28, 30), (118, 116, 112), (226, 223, 217)
OK, BAD = (52, 168, 103), (214, 84, 70)
M, LEFT, IMG, GAP, ROWG, HEAD = 72, 300, 400, 24, 56, 190
names = list(scenes)
W, H = M + LEFT + 3 * IMG + 2 * GAP + M, HEAD + len(names) * (IMG + 64 + ROWG) + 40
board = Image.new("RGB", (W * S, H * S), CANVAS)
d = ImageDraw.Draw(board)


def P(*v):
    return tuple(int(x * S) for x in v)


d.text(P(M, 58), "Text to Blender: one prompt, three models", font=font(34, 1), fill=INK)
d.text(
    P(M, 104),
    "Each model writes a bpy script from the prompt. The script is run as written and rendered. "
    "Crashed scripts show what they built before the error.",
    font=font(16),
    fill=MUTE,
)
for j, (a, b) in enumerate(
    [
        ("Ministral 8B", "base model"),
        ("gpt-oss-120b", "teacher, served on Baseten"),
        ("Ministral 8B", "fine-tuned with Halo"),
    ]
):
    x = M + LEFT + j * (IMG + GAP)
    d.text(P(x, HEAD - 40), a, font=font(18, 1), fill=INK)
    d.text(P(x + d.textlength(a, font=font(18, 1)) / S + 8, HEAD - 38), b, font=font(15), fill=MUTE)
mask = Image.new("L", (IMG * S, IMG * S), 0)
ImageDraw.Draw(mask).rounded_rectangle((0, 0, IMG * S - 1, IMG * S - 1), radius=16 * S, fill=255)
blank = Image.open(os.path.join(work, "_empty.png")).convert("RGB")
for i, n in enumerate(names):
    y = HEAD + i * (IMG + 64 + ROWG)
    if i:
        d.line(P(M, y - ROWG / 2, W - M, y - ROWG / 2), fill=LINE, width=S)
    d.text(P(M, y + 4), n.capitalize(), font=font(22, 1), fill=INK)
    d.multiline_text(
        P(M, y + 44), "\n".join(textwrap.wrap(scenes[n]["prompt"], 34)), font=font(14), fill=MUTE, spacing=7 * S
    )
    for j, w in enumerate(("base", "gpt", "sft")):
        x = M + LEFT + j * (IMG + GAP)
        err, k = info[f"{n}_{w}"]
        im = (blank if k == 0 else Image.open(os.path.join(work, f"{n}_{w}.png")).convert("RGB")).resize(
            (IMG * S, IMG * S), Image.LANCZOS
        )
        if k == 0:
            di = ImageDraw.Draw(im)
            di.text(
                ((IMG * S - di.textlength("Nothing built", font=font(17, 10))) / 2, IMG * S / 2 - 12 * S),
                "Nothing built",
                font=font(17, 10),
                fill=(132, 129, 124),
            )
        board.paste(im, P(x, y), mask)
        d.rounded_rectangle(P(x, y, x + IMG, y + IMG), radius=16 * S, outline=LINE, width=S)
        d.ellipse(P(x + 2, y + IMG + 21, x + 12, y + IMG + 31), fill=BAD if err else OK)
        d.text(P(x + 20, y + IMG + 16), "Crashed" if err else "Ran to the end", font=font(15, 10), fill=INK)
        if err:
            d.text(
                P(x + 28 + d.textlength("Crashed", font=font(15, 10)) / S, y + IMG + 17), err, font=font(14), fill=MUTE
            )
board.resize((W, H), Image.LANCZOS).save(out)
