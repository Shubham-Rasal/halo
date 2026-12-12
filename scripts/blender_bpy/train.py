"""Train on Modal: Halo SFT on one B200 with the recipe (it reads the dataset from the Hub), then merge the adapter
into the base model on the halo-runs volume.

  python scripts/blender_bpy/train.py"""

from pathlib import Path

import modal

r = modal.Function.from_name("halo-blender-bpy", "train").remote(
    "examples/sft/ministral3/ministral3-8b-blender-bpy-lora.yaml",
    "/mnt/halo/blender/sft-lora",
    "/mnt/halo/blender/sft-merged",
)
print(f"exit {r['code']}, merge exit {r['merge_code']}, {r['wall_s']} s")
Path("train.log").write_text(r["log"])
