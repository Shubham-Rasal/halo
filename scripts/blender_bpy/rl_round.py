"""One round of offline GRPO with Blender as the reward: the current model writes 8 scripts per task, Blender scores
each (fraction of scene checks passed, 0 if it raised), the groups go to Halo's offline GRPO trainer, and the adapter
is merged into the model the next round starts from.

  python scripts/blender_bpy/rl_round.py --round 1 --model /mnt/halo/blender/v2/sft-merged \
      --tasks scripts/blender_bpy/data/v2/rl_tasks.jsonl"""

import argparse
import io
import json
import statistics
import time
from pathlib import Path

import modal
import yaml
from extract import code_of

HERE = Path(__file__).parent
RECIPE = HERE.parent.parent / "examples/grpo/offline/ministral3/offline-grpo-ministral3-8b-blender-bpy-lora.yaml"

p = argparse.ArgumentParser()
p.add_argument("--round", type=int, required=True)
p.add_argument("--model", required=True)
p.add_argument("--tasks", required=True)
p.add_argument("--n", type=int, default=8)
p.add_argument("--start", type=int, default=0)
p.add_argument("--count", type=int, default=0)
p.add_argument("--out", default=str(HERE / "results" / "rl"))
a = p.parse_args()

rows = [json.loads(line) for line in Path(a.tasks).read_text().splitlines()]
rows = rows[a.start : a.start + a.count] if a.count else rows[a.start :]
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
t = time.perf_counter()
s = modal.Function.from_name("halo-blender-bpy", "sample").remote(
    [r["prompt"] for r in rows], model=a.model, n=a.n, seed=100 + a.round, max_tokens=1536
)
items = [{"task": r, "script": code_of(x)} for r, ts in zip(rows, s["texts"], strict=True) for x in ts]
score = modal.Function.from_name("halo-blender-bpy", "score")
res = [x for i in range(0, len(items), 400) for x in score.remote(items[i : i + 400])]

groups, mixed = [], 0
for gi, r in enumerate(rows):
    texts = s["texts"][gi]
    rewards = [res[gi * a.n + j]["score"] for j in range(a.n)]
    mixed += len(set(rewards)) > 1
    groups.append(
        {
            "prompt": [{"role": "user", "content": r["prompt"]}],
            "completions": [[{"role": "assistant", "content": x}] for x in texts],
            "rewards": rewards,
        }
    )
stats = {
    "round": a.round,
    "model": a.model,
    "tasks": len(rows),
    "n": a.n,
    "mean_reward": round(statistics.mean(x["score"] for x in res), 4),
    "ran": round(statistics.mean(x["ran"] for x in res), 4),
    "groups_with_signal": mixed,
    "cut": s.get("cut"),
    "sample_s": s["gen_s"],
}
print(json.dumps(stats), flush=True)
(out / f"round{a.round}_groups.jsonl").write_text("".join(json.dumps(g) + "\n" for g in groups))

base = f"/blender/v2/rl/round{a.round}"
cfg = yaml.safe_load(RECIPE.read_text())
cfg["model_name_or_path"] = a.model
cfg["dataset"] = [f"/mnt/halo{base}/groups.jsonl"]
vol = modal.Volume.from_name("halo-runs")
with vol.batch_upload(force=True) as b:
    b.put_file(io.BytesIO((out / f"round{a.round}_groups.jsonl").read_bytes()), f"{base}/groups.jsonl")
    b.put_file(io.BytesIO(yaml.safe_dump(cfg, sort_keys=False).encode()), f"{base}/recipe.yaml")
r = modal.Function.from_name("halo-blender-bpy", "train").remote(
    f"/mnt/halo{base}/recipe.yaml",
    f"/mnt/halo{base}/lora",
    f"/mnt/halo{base}/merged",
    script="scripts/training/grpo/offline.py",
)
(out / f"round{a.round}_train.log").write_text(r["log"])
stats.update(
    code=r["code"], merge_code=r["merge_code"], train_wall_s=r["wall_s"], wall_s=round(time.perf_counter() - t)
)
(out / f"round{a.round}_stats.json").write_text(json.dumps(stats, indent=1))
print(json.dumps(stats), flush=True)
