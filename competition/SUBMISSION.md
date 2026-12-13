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

Ministral 3 8B now writes Blender 4.5 Python (bpy) scripts that build the scene a prompt describes. The base model knows roughly what to do and invents API calls, and 90% of its scripts on the held-out set crash.

Blender judges every step. Round one: gpt-oss-120b on Baseten wrote scripts for generated tasks in six families, the 1,806 that passed every scene check became SFT rows, and Halo's SFT script trained a LoRA. That model scored 0.98 on its own eval, but the eval tasks were near-copies of training tasks: on new phrasings it scored 0.61 and on hand-written scenes 0.53.

Round two fixed the data and added reinforcement learning:

- `tasks_v2.py` writes each sentence in one of several phrasings and adds multi-object families (scenes, stacks, tables, rings, grids). The eval phrasings never appear in training.
- SFT v2 on 5,103 rows that all pass in Blender: the 1,806 teacher rows, 2,282 scripts the v1 model wrote itself (shortest correct of 8), and 1,015 generator reference scripts where v1 never succeeded. The Baseten account ran out of credits, so no new teacher rows.
- Halo's offline GRPO (`scripts/training/grpo/offline.py`): the current model writes 8 scripts per task, Blender scores each one, and that score is the reward. Two rounds on harder tasks (`rl_round.py`), each merged before the next. A first round on easier tasks made held-out scores worse and was dropped.

## Result

Mean share of scene checks passed, 3 eval seeds per side, base model vs the final model:

| Test set | Base | SFT v2 | SFT v2 + GRPO |
|---|---|---|---|
| Held-out phrasings, 240 tasks (headline) | 0.056 | 0.943 | 0.957 |
| Hand-written scenes, 20 | 0.030 | 0.779 | 0.847 |
| Original eval, 240 tasks | 0.222 | 0.992 | 0.994 |

GRPO's gain holds on every seed (held-out 0.9559, 0.9567, 0.9589 against SFT v2's 0.948, 0.9436, 0.9384). On the hand-written scenes it lifted the share of scripts that run to 96.5%, but only 34.8% of its scripts pass every check.

## How to reproduce

```bash
modal deploy scripts/blender_bpy/modal_app.py
python scripts/blender_bpy/eval.py --model ShubhamRasal/ministral3-8b-blender-bpy-grpo --tasks scripts/blender_bpy/data/v2/eval_tasks.jsonl --samples 4 --max_tokens 2048 --seed 1
python scripts/blender_bpy/eval.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --tasks scripts/blender_bpy/data/v2/eval_tasks.jsonl --samples 4 --max_tokens 2048 --seed 1
```

The eval runs on Modal: vLLM on one B200 for sampling and Blender 4.5 in CPU containers for scoring. It needs Modal credentials and the Modal SDK, which the Halo image does not have. Training: `train.py` with `examples/sft/ministral3/ministral3-8b-blender-bpy-v2-lora.yaml`, then `rl_round.py` with `examples/grpo/offline/ministral3/offline-grpo-ministral3-8b-blender-bpy-lora.yaml`.

## What it builds on

Halo, Ministral 3 8B, gpt-oss-120b served by Baseten, and Blender's `bpy` 4.5 package. No other participant's work.

## Limits

The held-out set keeps the training families with new phrasings (character similarity to the nearest training task: median 0.585). On six open-ended scenes outside every family, one sample each, the final model ran 1 of 6 to the end, the same as the base model. Its failures are API slips, and the generator's terse reference rows taught it a one-line style it sometimes garbles. The checks test scene state; nothing scores how a scene looks.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Shubham-Rasal, 2026-12-12
