"""Runs inside the vLLM venv: chat-sample a model on a list of prompts. argv: in.json out.json"""

import json
import sys
import time
from pathlib import Path

from vllm import LLM, SamplingParams

t0 = time.perf_counter()
cfg = json.loads(Path(sys.argv[1]).read_text())
llm = LLM(
    model=cfg["model"],
    max_model_len=4096,
    limit_mm_per_prompt={"image": 0},
    gpu_memory_utilization=0.85,
    seed=cfg["seed"],
)
load_s = time.perf_counter() - t0
t1 = time.perf_counter()
outs = llm.chat(
    [[{"role": "user", "content": p}] for p in cfg["prompts"]],
    SamplingParams(n=cfg["n"], temperature=cfg["temperature"], max_tokens=cfg["max_tokens"], seed=cfg["seed"]),
)
Path(sys.argv[2]).write_text(
    json.dumps(
        {
            "texts": [[c.text for c in o.outputs] for o in outs],
            "load_s": round(load_s, 1),
            "gen_s": round(time.perf_counter() - t1, 1),
            "tokens": sum(len(c.token_ids) for o in outs for c in o.outputs),
            "cut": sum(c.finish_reason == "length" for o in outs for c in o.outputs),
        }
    )
)
