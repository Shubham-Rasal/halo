"""Score a model on the held-out Blender tasks: sample 4 scripts per task, run each in Blender 4.5, average the
fraction of scene checks passed. Needs the deployed Modal app (modal_app.py).

  python scripts/blender_bpy/eval.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --seed 1"""

import argparse
import collections
import json
import statistics
import time
from pathlib import Path

import modal
from extract import code_of

p = argparse.ArgumentParser()
p.add_argument("--model", default="mistralai/Ministral-3-8B-Instruct-2512-BF16")
p.add_argument("--tasks", default=str(Path(__file__).parent / "data" / "eval_tasks.jsonl"))
p.add_argument("--seed", type=int, default=1)
p.add_argument("--samples", type=int, default=4)
p.add_argument("--max_tokens", type=int, default=1024)
p.add_argument("--out", default="")
a = p.parse_args()

rows = [json.loads(line) for line in Path(a.tasks).read_text().splitlines()]
t = time.perf_counter()
s = modal.Function.from_name("halo-blender-bpy", "sample").remote(
    [r["prompt"] for r in rows], model=a.model, n=a.samples, seed=a.seed, max_tokens=a.max_tokens
)
items = [{"task": r, "script": code_of(x)} for r, ts in zip(rows, s["texts"], strict=True) for x in ts]
res = modal.Function.from_name("halo-blender-bpy", "score").remote(items)
k = a.samples
by = collections.defaultdict(list)
for i, x in enumerate(res):
    by[rows[i // k]["family"]].append(x)
summary = {
    "model": a.model,
    "seed": a.seed,
    "tasks": len(rows),
    "samples": k,
    "mean_score": round(statistics.mean(x["score"] for x in res), 4),
    "ran": round(statistics.mean(x["ran"] for x in res), 4),
    "perfect": round(statistics.mean(x["score"] == 1 for x in res), 4),
    "pass_at_k": round(
        statistics.mean(any(x["score"] == 1 for x in res[i : i + k]) for i in range(0, len(res), k)), 4
    ),
    "by_family": {f: round(statistics.mean(x["score"] for x in xs), 4) for f, xs in by.items()},
    "load_s": s["load_s"],
    "gen_s": s["gen_s"],
    "wall_s": round(time.perf_counter() - t, 1),
}
print(json.dumps(summary, indent=1))
if a.out:
    Path(a.out).write_text(json.dumps({"summary": summary, "texts": s["texts"], "results": res}))
