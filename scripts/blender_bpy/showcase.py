"""Hand-written scenes outside the generated task families, one sample per model: the base model and the fine-tuned
one on Modal (temperature 0.7), gpt-oss-120b on Baseten. Reads each scene's prompt from scripts.json and writes each
model's script back into it.

  BASETEN_API_KEY=... python scripts/blender_bpy/showcase.py scripts/blender_bpy/results/showcase/scripts.json"""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal
import requests
from extract import code_of
from tasks import PROMPT

path = Path(sys.argv[1])
scenes = json.loads(path.read_text())
prompts = [PROMPT.format(task=s["prompt"]) for s in scenes.values()]


def teacher(prompt):
    for _ in range(10):
        r = requests.post(
            "https://inference.baseten.co/v1/chat/completions",
            headers={"Authorization": f"Api-Key {os.environ['BASETEN_API_KEY']}"},
            json={
                "model": "openai/gpt-oss-120b",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 8000,
            },
            timeout=600,
        )
        if r.status_code == 429:
            time.sleep(6)
            continue
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"] or ""
    return ""


sample = modal.Function.from_name("halo-blender-bpy", "sample")
with ThreadPoolExecutor(8) as ex:
    base = ex.submit(sample.remote, prompts, n=1, temperature=0.7, max_tokens=2048)
    tuned = ex.submit(
        sample.remote, prompts, model="/mnt/halo/blender/sft-merged", n=1, temperature=0.7, max_tokens=2048
    )
    gpt = list(ex.map(teacher, prompts))
    replies = {
        "base": [t[0] for t in base.result()["texts"]],
        "gpt": gpt,
        "sft": [t[0] for t in tuned.result()["texts"]],
    }
for i, name in enumerate(scenes):
    for who, texts in replies.items():
        scenes[name][who] = code_of(texts[i])
path.write_text(json.dumps(scenes, indent=1))
