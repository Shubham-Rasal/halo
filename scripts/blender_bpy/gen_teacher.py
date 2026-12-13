"""Teacher scripts from gpt-oss-120b on Baseten: 8 tasks per request (the account allows 15 requests a minute), one
python block per task. Scripts are saved before scoring, and a rerun asks again only for requests that came back empty.

  BASETEN_API_KEY=... python scripts/blender_bpy/gen_teacher.py data/train_tasks.jsonl teacher.jsonl"""

import collections
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal
import requests

MODEL, K = "openai/gpt-oss-120b", 8
HEAD = (
    "Write one Python script for Blender 4.5 (bpy) per task below. Each script runs on its own, headless with "
    "`blender -b --python`, in a scene that starts completely empty (no default cube, camera or light). Use "
    "meters and the default unit scale.\n\nAnswer every task in order. For each task write a line `### Task <n>` "
    "followed by exactly one ```python code block, and nothing else.\n\n"
)
rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
out_path = sys.argv[2]
key = os.environ["BASETEN_API_KEY"]
gate = threading.Semaphore(4)
stats = collections.Counter()


def ask(chunk):
    body = HEAD + "\n\n".join(f"### Task {i + 1}\n{r['task']}" for i, r in enumerate(chunk))
    for _ in range(12):
        with gate:
            r = requests.post(
                "https://inference.baseten.co/v1/chat/completions",
                headers={"Authorization": f"Api-Key {key}"},
                json={
                    "model": MODEL,
                    "messages": [{"role": "user", "content": body}],
                    "max_tokens": 16000,
                    "temperature": 1.0,
                },
                timeout=600,
            )
        if r.status_code == 429:
            stats["429"] += 1
            time.sleep(float(r.headers.get("retry-after", 4)) + 1)
            continue
        if r.status_code >= 500:
            stats["5xx"] += 1
            time.sleep(5)
            continue
        r.raise_for_status()
        j = r.json()
        stats["ok"] += 1
        stats["tokens"] += j.get("usage", {}).get("completion_tokens", 0)
        parts = re.split(r"^### Task (\d+)\s*$", j["choices"][0]["message"].get("content") or "", flags=re.M)
        blocks = {}
        for n, seg in zip(parts[1::2], parts[2::2], strict=True):
            m = re.search(r"```(?:python|py)?\s*\n(.*?)```", seg, re.S)
            if m:
                blocks[int(n)] = m.group(1)
        return [blocks.get(i + 1, "") for i in range(len(chunk))]
    stats["gave_up"] += 1
    return [""] * len(chunk)


chunks = [rows[i : i + K] for i in range(0, len(rows), K)]
cache = out_path + ".scripts.json"
t = time.perf_counter()
scripts = json.loads(Path(cache).read_text()) if os.path.exists(cache) else [""] * len(rows)
redo = [ci for ci, c in enumerate(chunks) if not any(scripts[ci * K + j].strip() for j in range(len(c)))]
lock = threading.Lock()


def ask_and_keep(ci):
    try:
        got = ask(chunks[ci])
    except requests.HTTPError as e:  # a 402 (credits) or other client error: keep what came back and stop asking
        stats[f"http_{e.response.status_code}"] += 1
        return
    with lock:
        scripts[ci * K : ci * K + len(got)] = got
        Path(cache).write_text(json.dumps(scripts))


with ThreadPoolExecutor(8) as ex:
    list(ex.map(ask_and_keep, redo))
print(
    f"{len(redo)} requests in {time.perf_counter() - t:.0f} s, {dict(stats)}, "
    f"{sum(not s.strip() for s in scripts)} tasks without a script",
    flush=True,
)
score = modal.Function.from_name("halo-blender-bpy", "score")
items = [{"task": r, "script": s} for r, s in zip(rows, scripts, strict=True)]
res = [x for i in range(0, len(items), 250) for x in score.remote(items[i : i + 250])]
with open(out_path, "w") as f:
    for r, s, x in zip(rows, scripts, res, strict=True):
        f.write(
            json.dumps(
                {
                    "id": r["id"],
                    "family": r["family"],
                    "script": s,
                    "score": x["score"],
                    "ran": x["ran"],
                    "error": x["error"],
                }
            )
            + "\n"
        )
print(f"verified (score 1.0): {sum(x['score'] == 1 for x in res)} of {len(rows)}")
