# Dictation Training

Tools for training a dictation model (target: Qwen3-ASR-1.7B plus a LoRA adapter) that writes what you meant, not every "um" you said. Tracks srbryers/mahi#1232.

Python 3.10+, standard library only. No GPU needed for anything in this folder.

## Eval Suite

`dictation_eval/` scores a file of model outputs against an eval set. It does not run a model, so the same scorer grades the zero-shot baseline and the fine-tuned adapter.

| Metric | Measures | Gate |
|---|---|---|
| `wer` | Word errors against the clean reference | at most 15% |
| `filler_removal` | Spoken "um", "uh", "you know" left out | at least 90% |
| `self_correction` | "three, no wait, four" written as "four" | at least 80% |
| `space_vocab` | Names like "Mahi" spelled exactly, case included | at least 90% |
| `formatting` | Capitals, end punctuation, times, money | at least 90% |
| `prompt_hallucination` | Spoken questions answered instead of typed out | **exactly 0%** |

The 0% hallucination gate comes from the issue. The other thresholds are provisional starting points and should be set from the baseline run.

A missing output, or a metric with no eval cases, fails the run.

```sh
python -m dictation_eval.suite cases.jsonl predictions.jsonl --out report.json
```

Exit code 1 means a gate failed. Field definitions are in `dictation_eval/suite.py`.

## Training Set

`dictation_data/` mixes real spontaneous speech with synthetic messy dictation. Synthetic rows take a clean sentence and insert fillers and self-corrections into a spoken script; a text-to-speech step renders the script to audio on the GPU machine.

The builder stops with an error when:

- real speech falls below 50% of the mix
- any training row shares audio or text with the eval set
- a real row has no `source`, which is needed for licence tracking

```sh
python -m dictation_data.build --real real.jsonl --clean clean.jsonl \
    --eval-cases cases.jsonl --out train.jsonl
```

## Tests

```sh
cd training/dictation && python3 -m unittest discover -s tests -t .
```
