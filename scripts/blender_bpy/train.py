"""Train on Modal: a Halo recipe on one B200, then merge the adapter into its base model on the halo-runs volume.
With --data, a local JSONL is first copied to the volume path the recipe reads.

  python scripts/blender_bpy/train.py                                   # v1, dataset from the Hub
  python scripts/blender_bpy/train.py --config examples/sft/ministral3/ministral3-8b-blender-bpy-v2-lora.yaml \
      --name v2/sft --data sft_v2.jsonl:/blender/v2/sft.jsonl"""

import argparse
from pathlib import Path

import modal

p = argparse.ArgumentParser()
p.add_argument("--config", default="examples/sft/ministral3/ministral3-8b-blender-bpy-lora.yaml")
p.add_argument("--name", default="sft", help="run directory under /mnt/halo/blender/")
p.add_argument("--data", default="", help="local.jsonl:/path/in/volume")
p.add_argument("--log", default="train.log")
a = p.parse_args()

recipe = f"/blender/{a.name}/recipe.yaml"  # the recipe travels on the volume, so a redeploy is never needed for it
with modal.Volume.from_name("halo-runs").batch_upload(force=True) as b:
    b.put_file(str(Path(__file__).parents[2] / a.config), recipe)
    if a.data:
        local, remote = a.data.split(":")
        b.put_file(local, remote)
lora, merged = (
    ("/mnt/halo/blender/sft-lora", "/mnt/halo/blender/sft-merged")
    if a.name == "sft"
    else (f"/mnt/halo/blender/{a.name}-lora", f"/mnt/halo/blender/{a.name}-merged")
)
r = modal.Function.from_name("halo-blender-bpy", "train").remote(f"/mnt/halo{recipe}", lora, merged)
print(f"exit {r['code']}, merge exit {r['merge_code']}, {r['wall_s']} s, merged at {merged}")
Path(a.log).write_text(r["log"])
