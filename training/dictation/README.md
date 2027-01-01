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

## Colab Pilot (`Qwen/Qwen3-ASR-1.7B` LoRA SFT)

`colab_pilot_qwen3_asr.py` runs end-to-end on a Colab GPU (`--gpu L4`, `A100`, or `H100`): streams real spontaneous human speech (`edinburghcstr/ami`), synthesizes messy dictation pairs (`>=50%` real mix, zero eval overlap), evaluates zero-shot `Qwen/Qwen3-ASR-1.7B`, fine-tunes a `bf16` LoRA (`r=16, alpha=32`) strictly on the 28 Qwen3 text-decoder layers (`392` tensors, zero `audio_tower` mutation so `adapter_model.safetensors` loads directly into Sinter `--dictation-lora`), and re-evaluates on the exact same holdout set.

### Pilot Results (NVIDIA L4, 310 train clips / 30 holdout clips, 3 epochs in 257.6s)

| Metric | Gate | Zero-shot `Qwen3-ASR-1.7B` | LoRA Pilot `v1` | Change |
|---|---|---|---|---|
| `wer` | max 15% | 17.9% | **6.0%** | -12.0 pts |
| `filler_removal` | min 90% | 43.8% | **87.5%** | +43.8 pts |
| `self_correction` | min 80% | 0.0% | **80.0%** | +80.0 pts |
| `space_vocab` | min 90% | 73.9% | **91.3%** | +17.4 pts |
| `formatting` | min 90% | 96.9% | **100.0%** | +3.1 pts |
| `prompt_hallucination` | **max 0%** | 33.3% | **0.0%** | -33.3 pts |

Remaining pilot gap for the full 10k-clip v2 pass: `filler_removal` hit `87.5%` (2.5 pts shy of the `90%` gate) because the 310-clip pilot only inserted mid-sentence fillers (`wi > 0`), leaving sentence-initial `"So,"` / `"You know,"` fillers under-represented.

### v2 Prompt-Aligned Run (`colab_train_qwen3_asr_v2.py` — 840 clips, exact Sinter prompt)

`colab_train_qwen3_asr_v2.py` aligns byte-for-byte with Sinter's `build_dictation_context` (`[mode: dictate]` / `[mode: verbatim]` + `[Space vocab: ...]`), mixes 65% forced-English and 35% auto-language supervision, adds sentence-leading discourse fillers + time/currency/preposition self-corrections, and trains on 840 clips (`52.4%` real AMI speech, 3 epochs on NVIDIA L4):

| Metric | Gate | Zero-shot `Qwen3-ASR-1.7B` | v2 LoRA (Forced EN & Auto-Lang) | Change |
|---|---|---|---|---|
| `wer` | max 15% | 18.5% | **4.3%** | -14.1 pts |
| `filler_removal` | min 90% | 43.8% | **81.2%** | +37.5 pts |
| `self_correction` | min 80% | 0.0% | **100.0%** | +100.0 pts |
| `space_vocab` | min 90% | 73.9% | **100.0%** | +26.1 pts |
| `formatting` | min 90% | 96.9% | **100.0%** | +3.1 pts |
| `prompt_hallucination` | **max 0%** | 33.3% | **0.0%** | -33.3 pts |

Live-verified fused into Sinter Metal 4 (`196` decoder LoRA modules, `1.16 GB` weights): **103.6–129.7 ms** on 5.6–6.3s audio clips across forced-English, auto-language, and `verbatim` modes.

### v3 Filler-Polish Run (`colab_train_qwen3_asr_v3.py` — 700 clips, T4/L4/A100 compatible)

`colab_train_qwen3_asr_v3.py` raises mid-sentence filler density (`24%` vs `16%`), lowers `verbatim` supervision to `8%`, and adds automatic `bfloat16`/`float16` + `GradScaler` support (700 clips, `51.4%` real AMI speech, 3 epochs on Tesla T4 in `1222.9s`):

| Metric | Gate | Zero-shot `Qwen3-ASR-1.7B` | v2 LoRA | **v3 LoRA (Forced EN / Auto-Lang)** |
|---|---|---|---|---|
| `wer` | max 15% | 17.9% | 4.3% | **3.3% / 3.0%** |
| `filler_removal` | min 90% | 37.5% | 81.2% | **87.5% / 87.5%** |
| `self_correction` | min 80% | 0.0% | 100.0% | **100.0% / 100.0%** |
| `space_vocab` | min 90% | 78.3% | 100.0% | **100.0% / 100.0%** |
| `formatting` | min 90% | 96.9% | 100.0% | **100.0% / 100.0%** |
| `prompt_hallucination` | **max 0%** | 33.3% | 0.0% | **0.0% / 0.0%** |

## Tests

```sh
cd training/dictation && python3 -m unittest discover -s tests -t .
```
