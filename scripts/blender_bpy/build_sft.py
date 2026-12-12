"""SFT rows from teacher scripts that passed every check: the task's eval-format prompt, then the script in one block.

python scripts/blender_bpy/build_sft.py data/train_tasks.jsonl teacher.jsonl sft.jsonl"""

import json
import sys
from pathlib import Path

tasks = {json.loads(line)["id"]: json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()}
n = 0
with open(sys.argv[3], "w") as f:
    for line in Path(sys.argv[2]).read_text().splitlines():
        x = json.loads(line)
        if x["score"] != 1 or not x["script"].strip():
            continue
        f.write(
            json.dumps(
                {
                    "messages": [
                        {"role": "user", "content": tasks[x["id"]]["prompt"]},
                        {"role": "assistant", "content": "```python\n" + x["script"].strip() + "\n```"},
                    ]
                }
            )
            + "\n"
        )
        n += 1
print(f"{n} rows of {len(tasks)} tasks")
