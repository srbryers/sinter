"""Build the hybrid dictation training set.

Two inputs, one output:

* real.jsonl: real spontaneous human speech. Each row needs ``audio``,
  ``target`` (clean dictation text) and ``source`` (dataset name, for licence
  tracking). Optional ``fillers`` / ``corrections`` annotations.
* clean.jsonl: clean dictation sentences, ``{"text": ...}``. Each becomes a
  synthetic messy utterance: fillers and self-corrections are inserted into a
  ``spoken`` script, and ``target`` stays the clean text. A TTS step (run on
  the GPU box, not here) renders ``spoken`` to audio.

The builder enforces two rules and fails loudly when they break:

1. Real speech is at least ``MIN_REAL_FRACTION`` of the final mix.
2. No training row shares audio or target text with the eval set.

Usage::

    python -m dictation_data.build --real real.jsonl --clean clean.jsonl \
        --eval-cases cases.jsonl --out train.jsonl [--seed 0]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from dictation_eval.metrics import normalize_words
from dictation_eval.suite import load_jsonl

MIN_REAL_FRACTION = 0.5

FILLERS = ("um", "uh", "you know", "like", "I mean", "so", "er")
CORRECTION_CUES = ("no wait", "sorry", "I mean", "actually", "scratch that")


class MixError(ValueError):
    pass


def messify(text: str, rng: random.Random, filler_rate: float = 0.15, correction_rate: float = 0.5) -> dict:
    """Turn clean text into a messy spoken script with annotations.

    Self-corrections replace one content word with a nearby wrong word, then a
    cue, then the right word: "meet at three no wait four". Fillers go between
    words. The clean text is the training target.
    """
    words = text.split()
    spoken: list[str] = []
    fillers: list[str] = []
    corrections: list[dict] = []
    fix_at = -1
    if len(words) >= 3 and rng.random() < correction_rate:
        candidates = [i for i, w in enumerate(words) if len(w.strip(".,?!")) > 3]
        if candidates:
            fix_at = rng.choice(candidates)
    for i, w in enumerate(words):
        if i > 0 and rng.random() < filler_rate:
            f = rng.choice(FILLERS)
            spoken.append(f + ",")
            fillers.append(f)
        if i == fix_at:
            core = w.strip(".,?!")
            # A wrong word drawn from the same sentence keeps the vocabulary in
            # domain; fall back to a reversed token if the sentence is uniform.
            others = [x.strip(".,?!") for x in words if x.strip(".,?!").lower() != core.lower()]
            wrong = rng.choice(others) if others else core[::-1]
            cue = rng.choice(CORRECTION_CUES)
            spoken.extend([wrong, cue + ","])
            corrections.append({"discarded": f"{wrong} {cue}", "kept": core})
        spoken.append(w)
    return {"spoken": " ".join(spoken), "target": text, "fillers": fillers, "corrections": corrections}


def _key(text: str) -> str:
    return " ".join(normalize_words(text))


def build(real: list[dict], clean: list[dict], eval_cases: list[dict], seed: int = 0,
          synthetic_limit: int | None = None) -> list[dict]:
    rng = random.Random(seed)
    eval_audio = {c["audio"] for c in eval_cases if "audio" in c}
    eval_text = {_key(c["reference"]) for c in eval_cases}

    rows: list[dict] = []
    for r in real:
        for f in ("audio", "target", "source"):
            if f not in r:
                raise MixError(f"real row missing {f!r}: {r}")
        rows.append({**r, "kind": "real"})

    # Cap synthetic so real stays >= MIN_REAL_FRACTION.
    max_synth = int(len(rows) * (1 - MIN_REAL_FRACTION) / MIN_REAL_FRACTION)
    if synthetic_limit is not None:
        max_synth = min(max_synth, synthetic_limit)
    pool = list(clean)
    rng.shuffle(pool)
    for i, c in enumerate(pool[:max_synth]):
        m = messify(c["text"], rng)
        rows.append({"id": f"synth-{seed}-{i}", "kind": "synthetic", "source": "synthetic", **m})

    leaks = [r for r in rows if r.get("audio") in eval_audio or _key(r["target"]) in eval_text]
    if leaks:
        raise MixError(f"{len(leaks)} training rows overlap the eval set, e.g. {leaks[0]}")
    check_mix(rows)
    rng.shuffle(rows)
    return rows


def check_mix(rows: list[dict]) -> float:
    if not rows:
        raise MixError("empty training set")
    frac = sum(1 for r in rows if r["kind"] == "real") / len(rows)
    if frac < MIN_REAL_FRACTION:
        raise MixError(f"real speech is {frac:.1%} of the mix; need >= {MIN_REAL_FRACTION:.0%}")
    return frac


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--real", required=True)
    p.add_argument("--clean", required=True)
    p.add_argument("--eval-cases", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    rows = build(load_jsonl(args.real), load_jsonl(args.clean), load_jsonl(args.eval_cases), args.seed)
    with open(args.out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    real = sum(1 for r in rows if r["kind"] == "real")
    print(f"wrote {len(rows)} rows to {Path(args.out)}: {real} real, {len(rows) - real} synthetic")
    return 0


if __name__ == "__main__":
    sys.exit(main())
