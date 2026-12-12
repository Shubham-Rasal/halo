# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): mistral-small-4-tokenization-cpu16
- Best-use tracks: modal
- Team lead: @Shubham-Rasal
- Branch of the public fork that holds the final code: opt-mistral

## What changed and why

Text-mode preparation called the tokenizer once per document, then dropped rejected rows with a Python predicate
over a 16-worker pool. `build_text_batch_processor` (`halo/data/pipeline/text_rows.py`) now encodes each map batch
in one tokenizer call, so the Rust tokenizer works through a batch with no Python round trip per document.
`valid_token_rows` (`halo/data/pipeline/rejected_rows.py`) judges a whole Arrow batch of tokenized rows from list
lengths and one cumulative sum over the flattened mask, and `halo/data/preprocessed/tokenization.py` runs it in one
process, since starting a pool cost more than the scan. The token ids are bit-identical, and the stage uses fewer
CPU seconds as well as less wall time.

## Result

Row `mistral-small-4-tokenization-cpu16`, CPU only, 16 map workers on 16 pinned CPUs, 3 interleaved repeats per
side, no seed, base `d18283633f241412d888c2d9a3c3858698be38bd`. The checks `inputs`, `batch_digests`,
`cold_launches` and `whole_launch` passed on every repeat.

- whole sample: 4463723.5 to 6009793.4 text-tokens/s, gain 1.3464

The same commit measures 1.314x on the sibling row `mistral-small-4-data-processing-cpu16` (4014.3 to 5276.2
rows/s, 3 repeats per side, all four checks passed).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16
```

No GPU is used (`run.gpus` is 1, as the kit asks for a tokenization row). Measured on a Modal container with 16
CPUs and 64 GiB RAM, in the public image `halo:blackwell-1.3.0`. The command takes about 3 minutes from an empty cache.

## What it builds on

Nothing.

## Limits

Only text mode changes: chat-mode preparation still tokenizes one conversation per call. The measurement is one
16-CPU machine and one tokenizer family, and that machine's absolute tokens/s sit below the kit's reference run.
The filter runs in one process whatever `HALO_DATASET_NUM_PROC` says. The gigatoken backend returned the same ids
for a batch on three tokenizers but was not timed.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Shubham-Rasal, 2026-12-12
