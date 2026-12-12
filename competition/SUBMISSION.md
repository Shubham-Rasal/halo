# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Best-use tracks: baseten, modal
- Team lead: @Shubham-Rasal
- Branch of the public fork that holds the final code: ft-mistral-blender

## What changed and why

Ministral 3 8B now writes Blender 4.5 Python (bpy) scripts that build the scene a prompt describes. The base model knows roughly what to do and invents API calls: options Blender does not have, `bpy.data.lamps`, a material with no node tree.

Blender itself checks the training data. `scripts/blender_bpy/tasks.py` generates scene tasks in six families (primitives, materials, rows of objects, lights, modifiers, parenting), each with checks on the finished scene. gpt-oss-120b on Baseten wrote a script for each of 1,947 training tasks. Every script ran headless in a fresh, empty Blender 4.5 scene on Modal, and the 1,806 that passed every check became the SFT rows. A LoRA on the language model's projections was trained with Halo's SFT script on one B200 (220 steps, 286.8 s, eval loss 0.1264) and merged into the base.

## Result

On 240 held-out tasks, 4 scripts per task at temperature 1.0, the mean fraction of scene checks passed went from 0.2216 to 0.9837, the mean of eval seeds 1, 2 and 3 for each side (0.214, 0.2257, 0.2251 before; 0.9861, 0.9872, 0.9778 after). The share of scripts that run at all went from 0.2569 to 0.984. Every family improved; parenting went from 0.038 to 0.975.

On six hand-written open-ended scenes the result reverses: the fine-tuned model's scripts all crashed, against 1 of 6 for the base model.

## How to reproduce

```bash
modal deploy scripts/blender_bpy/modal_app.py
python scripts/blender_bpy/eval.py --model ShubhamRasal/ministral3-8b-blender-bpy --seed 1
python scripts/blender_bpy/eval.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --seed 1
```

The eval runs on Modal: vLLM on one B200 for sampling and Blender 4.5 in CPU containers for scoring. It needs Modal credentials and the Modal SDK, which the Halo image does not have. The data and training steps are `gen_teacher.py`, `build_sft.py` and `train.py` in the same folder. The recipe is `examples/sft/ministral3/ministral3-8b-blender-bpy-lora.yaml`.

## What it builds on

Halo, Ministral 3 8B, gpt-oss-120b served by Baseten, and Blender's `bpy` 4.5 package. No other participant's work.

## Limits

The eval tasks come from the same generator as the training tasks. They share its sentence templates with other names and values. Every eval task is within a character similarity of 0.90 to 1.0 of some training task (median 0.963), so the eval measures these six families only. The open-ended scenes show the gap: the model assumes a new object already has a material slot, and five of its six scripts crash on that. The checks test scene state; nothing scores how a scene looks.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Shubham-Rasal, 2026-12-12
