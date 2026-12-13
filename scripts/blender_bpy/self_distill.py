"""Rejection sampling: a model writes n scripts per task, Blender scores each, and the shortest script that passed every
check becomes an SFT row. Used for the v2 data from the v1 model when the Baseten teacher ran out of credits.

  python scripts/blender_bpy/self_distill.py --model ShubhamRasal/ministral3-8b-blender-bpy \
      --tasks scripts/blender_bpy/data/v2/train_tasks.jsonl --out sft_v2_self.jsonl"""

import argparse
import collections
import json
import time
from pathlib import Path

import modal
from extract import code_of

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--tasks", required=True)
p.add_argument("--out", required=True)
p.add_argument("--n", type=int, default=8)
p.add_argument("--seed", type=int, default=7)
a = p.parse_args()

rows = [json.loads(line) for line in Path(a.tasks).read_text().splitlines()]
seen, uniq = set(), []
for r in rows:  # one row per distinct prompt
    if r["task"] not in seen:
        seen.add(r["task"])
        uniq.append(r)
rows = uniq
t = time.perf_counter()
s = modal.Function.from_name("halo-blender-bpy", "sample").remote(
    [r["prompt"] for r in rows], model=a.model, n=a.n, seed=a.seed, max_tokens=1536
)
items = [{"task": r, "script": code_of(x)} for r, ts in zip(rows, s["texts"], strict=True) for x in ts]
chunks = [items[i : i + 300] for i in range(0, len(items), 300)]
res = [x for part in modal.Function.from_name("halo-blender-bpy", "score").map(chunks) for x in part]
kept, by = 0, collections.defaultdict(lambda: [0, 0])
with open(a.out, "w") as f:
    for gi, r in enumerate(rows):
        ok = [items[gi * a.n + j]["script"] for j in range(a.n) if res[gi * a.n + j]["score"] == 1]
        by[r["family"]][1] += 1
        if not ok:
            continue
        by[r["family"]][0] += 1
        kept += 1
        best = min(ok, key=len).strip()
        f.write(
            json.dumps(
                {
                    "messages": [
                        {"role": "user", "content": r["prompt"]},
                        {"role": "assistant", "content": f"```python\n{best}\n```"},
                    ]
                }
            )
            + "\n"
        )
print(
    json.dumps(
        {
            "tasks": len(rows),
            "kept": kept,
            "by_family": {k: f"{v[0]}/{v[1]}" for k, v in by.items()},
            "mean_score": round(sum(x["score"] for x in res) / len(res), 4),
            "gen_s": s["gen_s"],
            "wall_s": round(time.perf_counter() - t),
        }
    )
)
